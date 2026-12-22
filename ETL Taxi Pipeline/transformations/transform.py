from pyspark import pipelines as dp
from pyspark.sql import functions as F


# Transform: čišćenje dataset-a i feature engineering (FE)
@dp.materialized_view(name="trips_transformed")
def trips_transformed():
    df = spark.read.table("trips_raw")

    # ------------------------------------------------------------
    # 0) Osnovna priprema: trajanje (min), i kolone za vreme (hour/dow)
    # ------------------------------------------------------------
    df0 = (
        df
        .withColumn("pickup_ts", F.col("tpep_pickup_datetime"))
        .withColumn("dropoff_ts", F.col("tpep_dropoff_datetime"))
        .withColumn("pickup_unix", F.unix_timestamp("pickup_ts"))
        .withColumn("dropoff_unix", F.unix_timestamp("dropoff_ts"))
        .withColumn("trip_duration_sec", (F.col("dropoff_unix") - F.col("pickup_unix")).cast("long"))
        .withColumn("trip_duration_min", (F.col("trip_duration_sec") / F.lit(60.0)))
        .withColumn("pickup_hour", F.hour("pickup_ts"))
        .withColumn("pickup_dow", F.dayofweek("pickup_ts"))  # 1=Sunday ... 7=Saturday
    )

    # ------------------------------------------------------------
    # 1) Imputacije NULL vrednosti (domen-razumno) i osnovna standardizacija
    #    - passenger_count -> 1
    #    - RatecodeID -> 1
    #    - store_and_fwd_flag -> 'N'
    #    - congestion_surcharge, Airport_fee -> 0.0
    # ------------------------------------------------------------
    df1 = (
        df0
        .withColumn("passenger_count", F.coalesce(F.col("passenger_count"), F.lit(1)))
        .withColumn("RatecodeID", F.coalesce(F.col("RatecodeID"), F.lit(1)))
        .withColumn("store_and_fwd_flag", F.coalesce(F.col("store_and_fwd_flag"), F.lit("N")))
        .withColumn("congestion_surcharge", F.coalesce(F.col("congestion_surcharge"), F.lit(0.0)))
        .withColumn("Airport_fee", F.coalesce(F.col("Airport_fee"), F.lit(0.0)))
    )

    # ------------------------------------------------------------
    # 2) Finansijska kanonizacija: components_sum + canonical_total
    #    - components_sum: zbir svih komponenti (NULL -> 0)
    #    - canonical_total: uzmi total_amount ako je konzistentan; inače koristi components_sum
    # ------------------------------------------------------------
    components = [
        "fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount",
        "improvement_surcharge", "congestion_surcharge", "Airport_fee", "cbd_congestion_fee"
    ]

    sum_expr = F.lit(0.0)
    for c in components:
        if c in df1.columns:
            sum_expr = sum_expr + F.coalesce(F.col(c), F.lit(0.0))

    tol = 0.001

    df2 = (
        df1
        .withColumn("components_sum", sum_expr)
        .withColumn("total_minus_components", (F.col("total_amount") - F.col("components_sum")).cast("double"))
        .withColumn(
            "canonical_total_amount",
            F.when(
                F.col("total_amount").isNull(), F.col("components_sum")
            ).when(
                F.abs(F.col("total_minus_components")) <= F.lit(tol), F.col("total_amount")
            ).otherwise(F.col("components_sum"))
        )
    )

    # ------------------------------------------------------------
    # 3) Filtriranje očigledno loših redova (hard rules)
    #    - negativni iznosi (fare/total/tip) -> DROP
    #    - trajanje <= 0 -> DROP
    #    - trajanje > 180 min -> DROP (3h cap)
    #    - trip_distance < 0 -> DROP
    #    - opcionalno: drop ekstremno kratko trajanje (<0.5 min) jer je često noise
    # ------------------------------------------------------------
    df3 = (
        df2
        .filter(F.col("fare_amount").isNotNull() & (F.col("fare_amount") >= 0))
        .filter(F.col("total_amount").isNotNull() & (F.col("total_amount") >= 0))
        .filter(F.col("tip_amount").isNotNull() & (F.col("tip_amount") >= 0))
        .filter(F.col("trip_distance").isNotNull() & (F.col("trip_distance") >= 0))
        .filter(F.col("trip_duration_min").isNotNull() & (F.col("trip_duration_min") > 0) & (F.col("trip_duration_min") <= 180))
        .filter(F.col("trip_duration_min") >= 0.5)  # prag za ultra-kratke (prilagodi po potrebi)
    )

    # ------------------------------------------------------------
    # 4) “Soft” trimming outlier-a (winsor/cap) preko percentila (preporuka)
    #    - Izračunaj p99.5 za distance, canonical_total, duration i capuj.
    #    - Ovo pomaže stabilnosti regresije i robustnosti modela.
    # ------------------------------------------------------------
    # Napomena: approxQuantile je akcija, a u pipeline-u akcija ne sme da postoji. Zato se koristi percentile_approx iz Functions
    q = [0.995]
    rel_err = 0.001

    caps = df3.agg(
        F.percentile_approx("trip_distance", q[0], int(1 / rel_err)).alias("dist_cap"),  #percentile_approx prima accuracy, a ne grešku, zato 1/err
        F.percentile_approx("trip_duration_min", q[0], int(1 / rel_err)).alias("dur_cap"),
        F.percentile_approx("canonical_total_amount", q[0], int(1 / rel_err)).alias("tot_cap"),
    )
    df3 = df3.crossJoin(caps)
    dist_cap, dur_cap, tot_cap = F.col("dist_cap"), F.col("dur_cap"), F.col("tot_cap")

    df4 = df3
    if dist_cap is not None:
        df4 = df4.withColumn("trip_distance_capped", F.when(F.col("trip_distance") > dist_cap, dist_cap).otherwise(F.col("trip_distance")))
    else:
        df4 = df4.withColumn("trip_distance_capped", F.col("trip_distance"))

    df4 = (
        df4
        .withColumn("trip_duration_min_capped", F.when(F.col("trip_duration_min") > dur_cap, dur_cap).otherwise(F.col("trip_duration_min")))
        .withColumn("canonical_total_amount_capped", F.when(F.col("canonical_total_amount") > tot_cap, tot_cap).otherwise(F.col("canonical_total_amount")))
    )

    # ------------------------------------------------------------
    # 5) Retke kategorije -> OTHER (da model ne dobije “jednokratne” kategorije)
    #    - payment_type: mapiraj vrednosti koje nisu u (1,2,3,4) u 99
    #    - RatecodeID: zadrži najčešće (1..5) a ostalo 99
    #    - VendorID: zadrži 1,2 (tipično) a ostalo 99
    # ------------------------------------------------------------
    df5 = (
        df4
        .withColumn("payment_type_clean",
                    F.when(F.col("payment_type").isin([1,2,3,4]), F.col("payment_type")).otherwise(F.lit(99)))
        .withColumn("RatecodeID_clean",
                    F.when(F.col("RatecodeID").isin([1,2,3,4,5]), F.col("RatecodeID")).otherwise(F.lit(99)))
        .withColumn("VendorID_clean",
                    F.when(F.col("VendorID").isin([1,2]), F.col("VendorID")).otherwise(F.lit(99)))
    )

    # ------------------------------------------------------------
    # 6) Osnovni FE feature-i (numerički stabilni i često korisni)
    #    - unit price: fare per distance
    #    - tip ratio: tip / canonical_total
    #    - log transform (opciono) za regresiju
    # ------------------------------------------------------------
    df_ready = (
        df5
        .withColumn("fare_per_distance",
                    F.when(F.col("trip_distance_capped") > 0, F.col("fare_amount") / F.col("trip_distance_capped")))
        .withColumn("tip_ratio",
                    F.when(F.col("canonical_total_amount_capped") > 0, F.col("tip_amount") / F.col("canonical_total_amount_capped")).otherwise(F.lit(0.0)))
        .withColumn("is_weekend", F.col("pickup_dow").isin([1,7]).cast("int"))
        .withColumn("log_total", F.log1p(F.col("canonical_total_amount_capped")))
        .withColumn("log_distance", F.when(F.col("trip_distance_capped").isNotNull(), F.log1p(F.col("trip_distance_capped"))))
        .withColumn("log_duration", F.log1p(F.col("trip_duration_min_capped")))
    )

    # ------------------------------------------------------------
    # 7) Finalni izbor kolona (čist, FE/model-ready set)
    #    - ostavi original targete + canonical + clean kategorije + FE kolone
    # ------------------------------------------------------------
    final_cols = [
        # target candidate-i
        "total_amount", "canonical_total_amount_capped",
        # osnovne numerike
        "trip_distance_capped", "trip_duration_min_capped", "passenger_count",
        # finansije
        "fare_amount", "tip_amount", "tolls_amount", "extra", "mta_tax",
        "improvement_surcharge", "congestion_surcharge", "Airport_fee", "cbd_congestion_fee",
        # kategorije (očišćene)
        "VendorID_clean", "RatecodeID_clean", "payment_type_clean", "store_and_fwd_flag",
        "PULocationID", "DOLocationID",
        # vreme
        "pickup_hour", "pickup_dow", "is_weekend",
        # FE
        "fare_per_distance", "tip_ratio", "log_total", "log_distance", "log_duration",
    ]

    final_cols = [c for c in final_cols if c in df_ready.columns]
    df_ready = df_ready.select(final_cols)

    return df_ready