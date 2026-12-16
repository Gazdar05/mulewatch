-- Write one label table to a Parquet file (path is bound; the table name is chosen in code
-- from a fixed list, see db.export_parquet).
COPY (SELECT * FROM {table}) TO $path (FORMAT PARQUET);
