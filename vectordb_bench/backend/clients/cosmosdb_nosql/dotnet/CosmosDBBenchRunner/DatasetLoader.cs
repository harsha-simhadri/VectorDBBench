using Amazon.S3;
using Amazon.S3.Model;
using Parquet;
using Parquet.Schema;

namespace CosmosDBBenchRunner;

/// <summary>
/// Downloads and parses VectorDBBench dataset files (parquet) from S3.
/// </summary>
public class DatasetLoader
{
    private readonly DatasetSettings _settings;
    private readonly string _cacheDir;

    public DatasetLoader(DatasetSettings settings)
    {
        _settings = settings;
        _cacheDir = Path.GetFullPath(settings.LocalCacheDir);
        Directory.CreateDirectory(_cacheDir);
    }

    public async Task<(float[][] QueryVectors, int[][] GroundTruth)> LoadTestDataAsync()
    {
        Console.WriteLine("Loading test dataset...");

        var testPath = await DownloadIfNeededAsync(_settings.TestFile);
        var neighborsPath = await DownloadIfNeededAsync(_settings.NeighborsFile);

        var queryVectors = await ReadVectorsFromParquetAsync(testPath);
        var groundTruth = await ReadNeighborsFromParquetAsync(neighborsPath);

        Console.WriteLine($"  Query vectors: {queryVectors.Length} x {queryVectors[0].Length}D");
        Console.WriteLine($"  Ground truth:  {groundTruth.Length} entries, top-{groundTruth[0].Length} each");

        return (queryVectors, groundTruth);
    }

    private async Task<string> DownloadIfNeededAsync(string fileName)
    {
        var localPath = Path.Combine(_cacheDir, fileName);
        if (File.Exists(localPath))
        {
            Console.WriteLine($"  Cached: {localPath}");
            return localPath;
        }

        Console.WriteLine($"  Downloading s3://{_settings.S3BucketName}/{_settings.S3Prefix}/{fileName} ...");
        var config = new AmazonS3Config
        {
            RegionEndpoint = Amazon.RegionEndpoint.GetBySystemName(_settings.S3Region),
        };
        // Public bucket — use anonymous credentials
        using var client = new AmazonS3Client(new Amazon.Runtime.AnonymousAWSCredentials(), config);

        var request = new GetObjectRequest
        {
            BucketName = _settings.S3BucketName,
            Key = $"{_settings.S3Prefix}/{fileName}",
        };

        using var response = await client.GetObjectAsync(request);
        await using var fileStream = File.Create(localPath);
        await response.ResponseStream.CopyToAsync(fileStream);

        Console.WriteLine($"  Downloaded: {localPath} ({new FileInfo(localPath).Length / 1024 / 1024} MB)");
        return localPath;
    }

    private static async Task<float[][]> ReadVectorsFromParquetAsync(string path)
    {
        using var reader = await ParquetReader.CreateAsync(path);
        var vectors = new List<float[]>();

        for (int g = 0; g < reader.RowGroupCount; g++)
        {
            using var rowGroupReader = reader.OpenRowGroupReader(g);
            // Find the embedding/vector column
            var schema = reader.Schema;
            var embCol = FindColumn(schema, "emb", "embedding", "vector");

            var dataFields = schema.GetDataFields();
            var embField = dataFields.FirstOrDefault(f =>
                f.Name.Equals(embCol, StringComparison.OrdinalIgnoreCase));

            if (embField == null)
                throw new InvalidOperationException(
                    $"Could not find embedding column. Available: {string.Join(", ", dataFields.Select(f => f.Name))}");

            var column = await rowGroupReader.ReadColumnAsync(embField);
            var rawData = column.Data;

            if (rawData is float[] flatFloats)
            {
                // Flat array — need to determine dimensions from other columns or array length
                int dim = GuessDimensions(flatFloats.Length, (int)rowGroupReader.RowCount);
                for (int i = 0; i < flatFloats.Length; i += dim)
                {
                    var vec = new float[dim];
                    Array.Copy(flatFloats, i, vec, 0, dim);
                    vectors.Add(vec);
                }
            }
            else if (rawData is float?[] nullableFloats)
            {
                int dim = GuessDimensions(nullableFloats.Length, (int)rowGroupReader.RowCount);
                for (int i = 0; i < nullableFloats.Length; i += dim)
                {
                    var vec = new float[dim];
                    for (int j = 0; j < dim; j++)
                        vec[j] = nullableFloats[i + j] ?? 0f;
                    vectors.Add(vec);
                }
            }
            else
            {
                throw new InvalidOperationException($"Unexpected embedding data type: {rawData.GetType()}");
            }
        }

        return vectors.ToArray();
    }

    private static async Task<int[][]> ReadNeighborsFromParquetAsync(string path)
    {
        using var reader = await ParquetReader.CreateAsync(path);
        var allNeighbors = new List<int[]>();

        for (int g = 0; g < reader.RowGroupCount; g++)
        {
            using var rowGroupReader = reader.OpenRowGroupReader(g);
            var dataFields = reader.Schema.GetDataFields();

            // Use "item" column for actual neighbor IDs; "id" is just the query index
            var neighborsField = dataFields.FirstOrDefault(f =>
                f.Name.Equals("item", StringComparison.OrdinalIgnoreCase))
                ?? dataFields.FirstOrDefault(f =>
                    f.Name.Contains("neighbor", StringComparison.OrdinalIgnoreCase) ||
                    f.Name.Contains("gt", StringComparison.OrdinalIgnoreCase))
                ?? dataFields[^1]; // fallback to last column

            var column = await rowGroupReader.ReadColumnAsync(neighborsField);
            var rawData = column.Data;

            if (rawData is long[] longIds)
            {
                int width = GuessDimensions(longIds.Length, (int)rowGroupReader.RowCount);
                for (int i = 0; i < longIds.Length; i += width)
                {
                    var row = new int[width];
                    for (int j = 0; j < width; j++)
                        row[j] = (int)longIds[i + j];
                    allNeighbors.Add(row);
                }
            }
            else if (rawData is long?[] nullableLongIds)
            {
                int width = GuessDimensions(nullableLongIds.Length, (int)rowGroupReader.RowCount);
                for (int i = 0; i < nullableLongIds.Length; i += width)
                {
                    var row = new int[width];
                    for (int j = 0; j < width; j++)
                        row[j] = (int)(nullableLongIds[i + j] ?? 0);
                    allNeighbors.Add(row);
                }
            }
            else if (rawData is int[] intIds)
            {
                int width = GuessDimensions(intIds.Length, (int)rowGroupReader.RowCount);
                for (int i = 0; i < intIds.Length; i += width)
                {
                    var row = new int[width];
                    Array.Copy(intIds, i, row, 0, width);
                    allNeighbors.Add(row);
                }
            }
            else if (rawData is int?[] nullableIntIds)
            {
                int width = GuessDimensions(nullableIntIds.Length, (int)rowGroupReader.RowCount);
                for (int i = 0; i < nullableIntIds.Length; i += width)
                {
                    var row = new int[width];
                    for (int j = 0; j < width; j++)
                        row[j] = nullableIntIds[i + j] ?? 0;
                    allNeighbors.Add(row);
                }
            }
            else
            {
                throw new InvalidOperationException($"Unexpected neighbors data type: {rawData.GetType()}");
            }
        }

        return allNeighbors.ToArray();
    }

    private static string FindColumn(ParquetSchema schema, params string[] candidates)
    {
        var fields = schema.GetDataFields();
        foreach (var candidate in candidates)
        {
            var match = fields.FirstOrDefault(f =>
                f.Name.Equals(candidate, StringComparison.OrdinalIgnoreCase));
            if (match != null) return match.Name;
        }
        // fallback: return the field with the most data (likely the embedding)
        return fields.OrderByDescending(f => f.Name.Length).First().Name;
    }

    private static int GuessDimensions(int totalElements, int rowCount)
    {
        if (rowCount <= 0) return totalElements;
        return totalElements / rowCount;
    }
}
