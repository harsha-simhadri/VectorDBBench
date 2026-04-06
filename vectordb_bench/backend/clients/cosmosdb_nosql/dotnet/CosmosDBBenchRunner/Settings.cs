using System.Text.Json;
using System.Text.Json.Serialization;

namespace CosmosDBBenchRunner;

public class Settings
{
    [JsonPropertyName("CosmosDb")]
    public CosmosDbSettings CosmosDb { get; set; } = new();

    [JsonPropertyName("Dataset")]
    public DatasetSettings Dataset { get; set; } = new();

    [JsonPropertyName("Benchmark")]
    public BenchmarkSettings Benchmark { get; set; } = new();

    public static Settings Load(string path)
    {
        var jsonText = File.ReadAllText(path);
        // Strip single-line comments (// ...) for JSONC support
        var lines = jsonText.Split('\n')
            .Select(line =>
            {
                var idx = FindCommentStart(line);
                return idx >= 0 ? line[..idx] : line;
            });
        var cleaned = string.Join('\n', lines);
        return JsonSerializer.Deserialize<Settings>(cleaned)
            ?? throw new InvalidOperationException("Failed to deserialize settings");
    }

    private static int FindCommentStart(string line)
    {
        bool inString = false;
        for (int i = 0; i < line.Length - 1; i++)
        {
            if (line[i] == '"' && (i == 0 || line[i - 1] != '\\'))
                inString = !inString;
            if (!inString && line[i] == '/' && line[i + 1] == '/')
                return i;
        }
        return -1;
    }
}

public class CosmosDbSettings
{
    [JsonPropertyName("AccountEndpoint")]
    public string AccountEndpoint { get; set; } = "";

    [JsonPropertyName("AccountKey")]
    public string AccountKey { get; set; } = "";

    [JsonPropertyName("SubscriptionId")]
    public string SubscriptionId { get; set; } = "";

    [JsonPropertyName("DatabaseName")]
    public string DatabaseName { get; set; } = "vectorbench";

    [JsonPropertyName("ContainerName")]
    public string ContainerName { get; set; } = "";

    [JsonPropertyName("PartitionKeyPath")]
    public string PartitionKeyPath { get; set; } = "/partitionKey";

    [JsonPropertyName("MaxRUPerSecond")]
    public int MaxRUPerSecond { get; set; } = 10000;

    [JsonPropertyName("PreferredReadRegions")]
    public List<string> PreferredReadRegions { get; set; } = new();

    [JsonPropertyName("VectorIndexType")]
    public string VectorIndexType { get; set; } = "diskANN";

    [JsonPropertyName("Dimensions")]
    public int Dimensions { get; set; } = 768;

    [JsonPropertyName("QuantizationByteSize")]
    public int QuantizationByteSize { get; set; } = 192;

    [JsonPropertyName("DistanceFunction")]
    public string DistanceFunction { get; set; } = "cosine";
}

public class DatasetSettings
{
    [JsonPropertyName("S3BucketName")]
    public string S3BucketName { get; set; } = "";

    [JsonPropertyName("S3Prefix")]
    public string S3Prefix { get; set; } = "";

    [JsonPropertyName("S3Region")]
    public string S3Region { get; set; } = "us-west-2";

    [JsonPropertyName("TrainFile")]
    public string TrainFile { get; set; } = "train.parquet";

    [JsonPropertyName("TestFile")]
    public string TestFile { get; set; } = "test.parquet";

    [JsonPropertyName("NeighborsFile")]
    public string NeighborsFile { get; set; } = "neighbors.parquet";

    [JsonPropertyName("LocalCacheDir")]
    public string LocalCacheDir { get; set; } = "./dataset_cache";
}

public class BenchmarkSettings
{
    [JsonPropertyName("ConcurrencyLevels")]
    public List<int> ConcurrencyLevels { get; set; } = new() { 1, 4, 16, 32 };

    [JsonPropertyName("DurationPerLevelSeconds")]
    public int DurationPerLevelSeconds { get; set; } = 30;

    [JsonPropertyName("TopK")]
    public int TopK { get; set; } = 10;

    [JsonPropertyName("IngestionBatchSize")]
    public int IngestionBatchSize { get; set; } = 100;

    [JsonPropertyName("IngestionConcurrency")]
    public int IngestionConcurrency { get; set; } = 4;

    [JsonPropertyName("SearchListMultipliers")]
    public List<int> SearchListMultipliers { get; set; } = new() { 5 };
}
