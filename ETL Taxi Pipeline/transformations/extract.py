from pyspark import pipelines as dp


# Extract: Auto Loader učitava nove parquet fajlove iz volume-a (već učitane preskače)
@dp.table(name="trips_raw",
          table_properties={
        "delta.feature.timestampNtz": "supported"
    })
def trips_raw():
    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "parquet")
        .load("/Volumes/workspace/default/yellow_taxi_dataset")
    )