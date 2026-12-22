from pyspark import pipelines as dp


# Load: finalna tabela koju čita model.
@dp.materialized_view(name="trips_ready")
@dp.expect_or_drop("distanca_veca_od_nule", "trip_distance_capped > 0")
@dp.expect_or_drop("fare_postoji", "fare_amount IS NOT NULL")
def trips_ready():
    return spark.read.table("trips_transformed")