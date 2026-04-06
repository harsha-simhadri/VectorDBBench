using System.Collections.Concurrent;
using System.Net;
using Microsoft.Azure.Cosmos;
using CosmosDBBenchServer;

var builder = WebApplication.CreateBuilder(args);
builder.WebHost.ConfigureKestrel(opts =>
{
    var port = args.Length > 0 && int.TryParse(args[0], out var p) ? p : 8901;
    opts.ListenLocalhost(port);
});
builder.Services.AddSingleton<CosmosService>();
var app = builder.Build();

// --- Health ---
app.MapGet("/api/health", () => Results.Ok(new StatusResponse(true, "ready")));

// --- Connect: initialize client + create DB/container with vector index ---
app.MapPost("/api/connect", async (ConnectRequest req, CosmosService svc) =>
{
    try
    {
        await svc.ConnectAsync(req);
        return Results.Ok(new StatusResponse(true));
    }
    catch (Exception ex)
    {
        return Results.Problem(ex.Message);
    }
});

// --- Drop container ---
app.MapPost("/api/drop", async (DropRequest req, CosmosService svc) =>
{
    try
    {
        await svc.DropAsync(req);
        return Results.Ok(new StatusResponse(true));
    }
    catch (Exception ex)
    {
        return Results.Problem(ex.Message);
    }
});

// --- Bulk insert ---
app.MapPost("/api/insert", async (InsertRequest req, CosmosService svc) =>
{
    try
    {
        var count = await svc.InsertAsync(req);
        return Results.Ok(new StatusResponse(true, $"Inserted {count} items"));
    }
    catch (Exception ex)
    {
        return Results.Problem(ex.Message);
    }
});

// --- Single vector search ---
app.MapPost("/api/search", async (SearchRequest req, CosmosService svc) =>
{
    try
    {
        var ids = await svc.SearchAsync(req);
        return Results.Ok(new SearchResult(ids));
    }
    catch (Exception ex)
    {
        return Results.Problem(ex.Message);
    }
});

// --- Batch vector search ---
app.MapPost("/api/search-batch", async (SearchBatchRequest req, CosmosService svc) =>
{
    try
    {
        var results = await svc.SearchBatchAsync(req);
        return Results.Ok(new SearchBatchResult(results));
    }
    catch (Exception ex)
    {
        return Results.Problem(ex.Message);
    }
});

// --- Optimize (index readiness) ---
app.MapPost("/api/optimize", async (OptimizeRequest req, CosmosService svc) =>
{
    try
    {
        await svc.OptimizeAsync(req);
        return Results.Ok(new StatusResponse(true));
    }
    catch (Exception ex)
    {
        return Results.Problem(ex.Message);
    }
});

// --- Graceful shutdown ---
app.MapPost("/api/shutdown", (IHostApplicationLifetime lifetime) =>
{
    lifetime.StopApplication();
    return Results.Ok(new StatusResponse(true, "shutting down"));
});

app.Run();

// =============================================================================
// Cosmos DB Service
// =============================================================================
public class CosmosService : IDisposable
{
    private CosmosClient? _client;
    private readonly ConcurrentDictionary<string, Container> _containers = new();

    private static string ContainerKey(string db, string container) => $"{db}/{container}";

    private static string MapDistanceFunction(string dist) => dist.ToLowerInvariant() switch
    {
        "cosine" => "cosine",
        "euclidean" => "euclidean",
        "dotproduct" => "dotproduct",
        "l2" => "euclidean",
        "ip" => "dotproduct",
        _ => "cosine",
    };

    public async Task ConnectAsync(ConnectRequest req)
    {
        _client?.Dispose();
        _client = new CosmosClient(req.Endpoint, req.Key, new CosmosClientOptions
        {
            ConnectionMode = ConnectionMode.Direct,
            AllowBulkExecution = true,
            MaxRetryAttemptsOnRateLimitedRequests = 50,
            MaxRetryWaitTimeOnRateLimitedRequests = TimeSpan.FromSeconds(60),
            CosmosClientTelemetryOptions = new CosmosClientTelemetryOptions
            {
                DisableDistributedTracing = true,
            },
        });

        var dbResponse = await _client.CreateDatabaseIfNotExistsAsync(req.DatabaseName);
        var database = dbResponse.Database;

        var distFn = MapDistanceFunction(req.DistanceFunction);

        var containerProperties = new ContainerProperties(req.ContainerName, "/partitionKey")
        {
            VectorEmbeddingPolicy = new(
            [
                new Embedding
                {
                    Path = "/embedding",
                    DataType = VectorDataType.Float32,
                    DistanceFunction = distFn switch
                    {
                        "cosine" => Microsoft.Azure.Cosmos.DistanceFunction.Cosine,
                        "euclidean" => Microsoft.Azure.Cosmos.DistanceFunction.Euclidean,
                        "dotproduct" => Microsoft.Azure.Cosmos.DistanceFunction.DotProduct,
                        _ => Microsoft.Azure.Cosmos.DistanceFunction.Cosine,
                    },
                    Dimensions = req.Dimensions,
                }
            ]),
            IndexingPolicy = new IndexingPolicy
            {
                VectorIndexes =
                {
                    new VectorIndexPath
                    {
                        Path = "/embedding",
                        Type = VectorIndexType.DiskANN,
                    }
                },
            },
        };

        var containerResponse = await database.CreateContainerIfNotExistsAsync(
            containerProperties,
            ThroughputProperties.CreateAutoscaleThroughput(req.Throughput));

        var key = ContainerKey(req.DatabaseName, req.ContainerName);
        _containers[key] = containerResponse.Container;
    }

    public async Task DropAsync(DropRequest req)
    {
        if (_client is null)
            throw new InvalidOperationException("Not connected");

        var key = ContainerKey(req.DatabaseName, req.ContainerName);
        try
        {
            var container = _client.GetContainer(req.DatabaseName, req.ContainerName);
            await container.DeleteContainerAsync();
        }
        catch (CosmosException ex) when (ex.StatusCode == HttpStatusCode.NotFound)
        {
            // Already gone
        }
        _containers.TryRemove(key, out _);
    }

    public async Task<int> InsertAsync(InsertRequest req)
    {
        var container = GetContainer(req.DatabaseName, req.ContainerName);
        var tasks = new List<Task>(req.Items.Count);

        foreach (var item in req.Items)
        {
            var doc = new VectorDocument
            {
                Id = item.Id,
                Embedding = item.Embedding,
                Metadata = item.Metadata,
                PartitionKey = "default",
            };
            tasks.Add(container.CreateItemAsync(doc, new PartitionKey("default")));
        }

        await Task.WhenAll(tasks);
        return req.Items.Count;
    }

    public async Task<List<long>> SearchAsync(SearchRequest req)
    {
        var container = GetContainer(req.DatabaseName, req.ContainerName);
        return await ExecuteVectorSearchAsync(container, req.QueryVector, req.K);
    }

    public async Task<List<List<long>>> SearchBatchAsync(SearchBatchRequest req)
    {
        var container = GetContainer(req.DatabaseName, req.ContainerName);

        using var semaphore = new SemaphoreSlim(req.MaxConcurrency);
        var tasks = req.QueryVectors.Select(async qv =>
        {
            await semaphore.WaitAsync();
            try
            {
                return await ExecuteVectorSearchAsync(container, qv, req.K);
            }
            finally
            {
                semaphore.Release();
            }
        });

        var results = await Task.WhenAll(tasks);
        return results.ToList();
    }

    public Task OptimizeAsync(OptimizeRequest req)
    {
        // DiskANN index is automatically built by Cosmos DB after data ingestion.
        // There's no explicit "build index" API; we just verify the container exists.
        _ = GetContainer(req.DatabaseName, req.ContainerName);
        return Task.CompletedTask;
    }

    private async Task<List<long>> ExecuteVectorSearchAsync(Container container, float[] queryVector, int k)
    {
        // Build the vector literal for the query
        var vectorLiteral = "[" + string.Join(",", queryVector) + "]";
        var queryText = $"SELECT TOP {k} c.metadata FROM c ORDER BY VectorDistance(c.embedding, {vectorLiteral})";

        var queryDef = new QueryDefinition(queryText);
        var options = new QueryRequestOptions { PartitionKey = new PartitionKey("default") };

        var ids = new List<long>(k);
        using var iterator = container.GetItemQueryIterator<dynamic>(queryDef, requestOptions: options);
        while (iterator.HasMoreResults)
        {
            var response = await iterator.ReadNextAsync();
            foreach (var item in response)
            {
                long metadataVal = (long)item.metadata;
                ids.Add(metadataVal);
            }
        }
        return ids;
    }

    private Container GetContainer(string databaseName, string containerName)
    {
        var key = ContainerKey(databaseName, containerName);
        if (_containers.TryGetValue(key, out var container))
            return container;

        if (_client is null)
            throw new InvalidOperationException("Not connected. Call /api/connect first.");

        container = _client.GetContainer(databaseName, containerName);
        _containers[key] = container;
        return container;
    }

    public void Dispose()
    {
        _client?.Dispose();
        GC.SuppressFinalize(this);
    }
}
