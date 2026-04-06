using System.Text.Json.Serialization;

namespace CosmosDBBenchServer;

public record ConnectRequest(
    string Endpoint,
    string Key,
    string DatabaseName,
    string ContainerName,
    int Dimensions,
    string DistanceFunction, // "cosine", "euclidean", "dotproduct"
    int Throughput = 10000
);

public record DropRequest(
    string DatabaseName,
    string ContainerName
);

public record InsertRequest(
    string DatabaseName,
    string ContainerName,
    List<EmbeddingItem> Items
);

public record EmbeddingItem(
    string Id,
    float[] Embedding,
    long Metadata
);

public record SearchRequest(
    string DatabaseName,
    string ContainerName,
    float[] QueryVector,
    int K = 100
);

public record SearchBatchRequest(
    string DatabaseName,
    string ContainerName,
    List<float[]> QueryVectors,
    int K = 100,
    int MaxConcurrency = 64
);

public record OptimizeRequest(
    string DatabaseName,
    string ContainerName
);

public record SearchResult(
    List<long> Ids
);

public record SearchBatchResult(
    List<List<long>> Results
);

public record StatusResponse(
    bool Success,
    string? Message = null
);

// Internal Cosmos DB document
public class VectorDocument
{
    [JsonPropertyName("id")]
    public string Id { get; set; } = "";

    [JsonPropertyName("embedding")]
    public float[] Embedding { get; set; } = Array.Empty<float>();

    [JsonPropertyName("metadata")]
    public long Metadata { get; set; }

    [JsonPropertyName("partitionKey")]
    public string PartitionKey { get; set; } = "default";
}
