using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using Azure.Identity;
using HdrHistogram;
using Microsoft.Azure.Cosmos;
using Newtonsoft.Json;

namespace CosmosDBBenchRunner;

/// <summary>
/// High-performance vector search benchmark runner for Cosmos DB NoSQL.
/// Optimized for maximum QPS: pre-computed query strings, fixed async
/// worker pool, stream-based result parsing, tuned connection params.
/// </summary>
public class BenchmarkRunner : IDisposable
{
    private readonly CosmosDbSettings _cosmosSettings;
    private readonly BenchmarkSettings _benchSettings;
    private CosmosClient? _client;
    private Container? _container;

    private string _idField = "id";
    private string _embeddingField = "embedding";
    private string? _partitionKeyValue;

    // Pre-computed query strings (avoids string.Join on 768 floats per call)
    private string[]? _precomputedQueryTexts;
    private QueryRequestOptions? _cachedRequestOptions;

    public BenchmarkRunner(CosmosDbSettings cosmosSettings, BenchmarkSettings benchSettings)
    {
        _cosmosSettings = cosmosSettings;
        _benchSettings = benchSettings;
    }

    public void Connect()
    {
        var options = new CosmosClientOptions
        {
            ConnectionMode = ConnectionMode.Direct,
            // Increase TCP connection capacity for high concurrency
            MaxTcpConnectionsPerEndpoint = 128,
            MaxRequestsPerTcpConnection = 32,
            // Disable overhead we don't need
            EnableContentResponseOnWrite = false,
            MaxRetryAttemptsOnRateLimitedRequests = 50,
            MaxRetryWaitTimeOnRateLimitedRequests = TimeSpan.FromSeconds(60),
            CosmosClientTelemetryOptions = new CosmosClientTelemetryOptions
            {
                DisableDistributedTracing = true,
            },
        };

        if (_cosmosSettings.PreferredReadRegions.Count > 0)
        {
            options.ApplicationPreferredRegions = _cosmosSettings.PreferredReadRegions;
        }

        if (string.IsNullOrWhiteSpace(_cosmosSettings.AccountKey))
        {
            Console.WriteLine("  Auth: DefaultAzureCredential (AAD)");
            _client = new CosmosClient(
                _cosmosSettings.AccountEndpoint,
                new DefaultAzureCredential(),
                options);
        }
        else
        {
            try
            {
                var keyClient = new CosmosClient(
                    _cosmosSettings.AccountEndpoint,
                    _cosmosSettings.AccountKey,
                    options);
                keyClient.ReadAccountAsync().GetAwaiter().GetResult();
                _client = keyClient;
                Console.WriteLine("  Auth: Account Key");
            }
            catch (CosmosException ex) when (ex.StatusCode == System.Net.HttpStatusCode.Unauthorized)
            {
                Console.WriteLine("  Key auth disabled, falling back to AAD (DefaultAzureCredential)...");
                _client = new CosmosClient(
                    _cosmosSettings.AccountEndpoint,
                    new DefaultAzureCredential(),
                    options);
            }
        }

        _container = _client.GetContainer(_cosmosSettings.DatabaseName, _cosmosSettings.ContainerName);
        Console.WriteLine($"Connected to {_cosmosSettings.AccountEndpoint}");
        Console.WriteLine($"  Database:  {_cosmosSettings.DatabaseName}");
        Console.WriteLine($"  Container: {_cosmosSettings.ContainerName}");
    }

    public async Task RunQueryBenchmarkAsync(float[][] queryVectors, int[][] groundTruth)
    {
        if (_container is null)
            throw new InvalidOperationException("Not connected");

        // Probe the container to discover partition key value
        Console.Write("Probing container...");
        var probeQuery = new QueryDefinition("SELECT TOP 1 c.id, c.partitionKey FROM c");
        using (var probeIter = _container.GetItemQueryIterator<Newtonsoft.Json.Linq.JObject>(probeQuery))
        {
            if (probeIter.HasMoreResults)
            {
                var probeResp = await probeIter.ReadNextAsync();
                foreach (var doc in probeResp)
                {
                    var pkVal = doc["partitionKey"]?.ToString();
                    if (!string.IsNullOrEmpty(pkVal))
                    {
                        _partitionKeyValue = pkVal;
                        Console.WriteLine($" partitionKey={_partitionKeyValue}");
                    }
                    else
                    {
                        Console.WriteLine(" (no partitionKey field found)");
                    }
                }
            }
            else
            {
                Console.WriteLine(" EMPTY CONTAINER!");
                return;
            }
        }

        // Cache request options (avoids repeated allocation)
        _cachedRequestOptions = new QueryRequestOptions
        {
            // Skip query engine gateway — go direct to partition (single-partition queries only)
            EnableOptimisticDirectExecution = true,
        };
        if (_partitionKeyValue != null)
            _cachedRequestOptions.PartitionKey = new PartitionKey(_partitionKeyValue);

        // Pre-compute all query SQL strings (biggest CPU-side optimization)
        Console.Write("Pre-computing query strings...");
        var topK = _benchSettings.TopK;
        _precomputedQueryTexts = new string[queryVectors.Length];
        Parallel.For(0, queryVectors.Length, i =>
        {
            _precomputedQueryTexts[i] = BuildQueryText(queryVectors[i], topK);
        });
        Console.WriteLine(" done.");

        // Validate with one query
        {
            var (probe, probeRU) = await ExecuteSearchFastAsync(_precomputedQueryTexts[0]);
            if (probe.Count == 0)
                Console.WriteLine("  WARNING: probe returned 0 results");
            else
                Console.WriteLine($"  Probe OK: {probe.Count} results, {probeRU:F1} RU/query");
        }

        Console.WriteLine();
        Console.WriteLine("=== Query-Only Benchmark ===");
        Console.WriteLine($"  Queries:      {queryVectors.Length}");
        Console.WriteLine($"  Top-K:        {topK}");
        Console.WriteLine($"  Duration/lvl: {_benchSettings.DurationPerLevelSeconds}s");
        Console.WriteLine($"  Concurrencies: [{string.Join(", ", _benchSettings.ConcurrencyLevels)}]");
        Console.WriteLine();

        // Warmup: concurrent warmup to establish all TCP connections
        var maxConc = _benchSettings.ConcurrencyLevels.Max();
        Console.Write($"Warming up ({maxConc} concurrent queries)...");
        var warmupTasks = new Task[maxConc];
        for (int i = 0; i < maxConc; i++)
        {
            var idx = i % queryVectors.Length;
            warmupTasks[i] = ExecuteSearchFastAsync(_precomputedQueryTexts[idx]);
        }
        await Task.WhenAll(warmupTasks);
        Console.WriteLine(" done.");
        Console.WriteLine();

        // Pre-compute ground truth HashSets (avoids allocation in hot loop)
        HashSet<long>[]? gtSets = null;
        if (groundTruth.Length > 0)
        {
            gtSets = new HashSet<long>[groundTruth.Length];
            for (int i = 0; i < groundTruth.Length; i++)
                gtSets[i] = new HashSet<long>(groundTruth[i].Take(topK).Select(x => (long)x));
        }

        foreach (var concurrency in _benchSettings.ConcurrencyLevels)
        {
            await RunConcurrencyLevelAsync(concurrency, gtSets);
        }
    }

    private async Task RunConcurrencyLevelAsync(int concurrency, HashSet<long>[]? gtSets)
    {
        var topK = _benchSettings.TopK;
        var durationSeconds = _benchSettings.DurationPerLevelSeconds;
        var queryCount = _precomputedQueryTexts!.Length;

        Console.WriteLine($"--- Concurrency: {concurrency} ---");

        // Per-worker histograms to avoid contention, merge at end
        var workerHistograms = new LongHistogram[concurrency];
        for (int i = 0; i < concurrency; i++)
            workerHistograms[i] = new LongHistogram(TimeStamp.Minutes(1), 3);

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(durationSeconds));
        var sw = Stopwatch.StartNew();

        // Fixed async worker pool — no Task.Run, no unbounded task list
        var workers = new Task<WorkerResult>[concurrency];
        for (int w = 0; w < concurrency; w++)
        {
            var workerId = w;
            workers[w] = WorkerLoopAsync(workerId, queryCount, topK, gtSets,
                workerHistograms[workerId], cts.Token);
        }

        var results = await Task.WhenAll(workers);
        sw.Stop();

        // Aggregate results
        var merged = new LongHistogram(TimeStamp.Minutes(1), 3);
        long totalQueries = 0, totalHits = 0, totalPossible = 0, totalErrors = 0;
        double totalRU = 0;
        for (int i = 0; i < concurrency; i++)
        {
            merged.Add(workerHistograms[i]);
            totalQueries += results[i].Queries;
            totalHits += results[i].RecallHits;
            totalPossible += results[i].RecallPossible;
            totalErrors += results[i].Errors;
            totalRU += results[i].TotalRU;
        }

        var elapsedSec = sw.Elapsed.TotalSeconds;
        var qps = totalQueries / elapsedSec;
        var ruPerSec = totalRU / elapsedSec;
        var ruPerQuery = totalQueries > 0 ? totalRU / totalQueries : 0;
        var recall = totalPossible > 0 ? (double)totalHits / totalPossible : 0.0;

        Console.WriteLine($"  Duration:   {elapsedSec:F1}s");
        Console.WriteLine($"  Queries:    {totalQueries}");
        Console.WriteLine($"  Errors:     {totalErrors}");
        Console.WriteLine($"  QPS:        {qps:F1}");
        Console.WriteLine($"  RU/s:       {ruPerSec:F0}  ({ruPerQuery:F1} RU/query)");
        Console.WriteLine($"  Latency p50: {merged.GetValueAtPercentile(50) / 1000.0:F1} ms");
        Console.WriteLine($"  Latency p95: {merged.GetValueAtPercentile(95) / 1000.0:F1} ms");
        Console.WriteLine($"  Latency p99: {merged.GetValueAtPercentile(99) / 1000.0:F1} ms");
        Console.WriteLine($"  Recall@{_benchSettings.TopK}:  {recall:P2}");
        Console.WriteLine();
    }

    private record struct WorkerResult(long Queries, long RecallHits, long RecallPossible, long Errors, double TotalRU);

    private async Task<WorkerResult> WorkerLoopAsync(
        int workerId, int queryCount, int topK, HashSet<long>[]? gtSets,
        LongHistogram histogram,
        CancellationToken ct)
    {
        long localQueries = 0, localHits = 0, localPossible = 0, localErrors = 0;
        double localRU = 0;
        int idx = workerId;

        while (!ct.IsCancellationRequested)
        {
            var qIdx = idx % queryCount;
            idx += 1;

            try
            {
                var querySw = Stopwatch.StartNew();
                var (results, ru) = await ExecuteSearchFastAsync(_precomputedQueryTexts![qIdx]);
                querySw.Stop();

                histogram.RecordValue((long)Math.Max(1, querySw.Elapsed.TotalMicroseconds));
                localQueries++;
                localRU += ru;

                if (gtSets != null && qIdx < gtSets.Length && results.Count > 0)
                {
                    var gt = gtSets[qIdx];
                    int hits = 0;
                    foreach (var r in results)
                        if (gt.Contains(r)) hits++;
                    localHits += hits;
                    localPossible += Math.Min(topK, gt.Count);
                }
            }
            catch
            {
                localErrors++;
            }
        }

        return new WorkerResult(localQueries, localHits, localPossible, localErrors, localRU);
    }

    /// <summary>
    /// Build the SQL query text with the vector literal pre-baked in.
    /// Uses a StringBuilder for efficient float->string conversion.
    /// </summary>
    private string BuildQueryText(float[] queryVector, int k)
    {
        // Estimate capacity: ~12 chars per float * 768 dims + query overhead
        var sb = new StringBuilder(queryVector.Length * 12 + 200);
        sb.Append("SELECT TOP ");
        sb.Append(k);
        sb.Append(" c.");
        sb.Append(_idField);
        sb.Append(" FROM c");
        // Filter by partition key so the query targets only the partition with data
        if (_partitionKeyValue != null)
        {
            sb.Append(" WHERE c.partitionKey = \"");
            sb.Append(_partitionKeyValue);
            sb.Append('"');
        }
        sb.Append(" ORDER BY VectorDistance(c.");
        sb.Append(_embeddingField);
        sb.Append(", [");
        for (int i = 0; i < queryVector.Length; i++)
        {
            if (i > 0) sb.Append(',');
            sb.Append(queryVector[i].ToString("G", CultureInfo.InvariantCulture));
        }
        sb.Append("])");
        return sb.ToString();
    }

    /// <summary>
    /// Execute search using pre-computed query text.
    /// Uses stream-based iteration to minimize deserialization overhead.
    /// </summary>
    private async Task<(List<long> ids, double ru)> ExecuteSearchFastAsync(string queryText)
    {
        var queryDef = new QueryDefinition(queryText);
        var ids = new List<long>(_benchSettings.TopK);
        double totalRU = 0;

        using var iterator = _container!.GetItemQueryStreamIterator(queryDef, requestOptions: _cachedRequestOptions);
        while (iterator.HasMoreResults)
        {
            using var response = await iterator.ReadNextAsync();
            totalRU += response.Headers.RequestCharge;
            if (!response.IsSuccessStatusCode)
                break;

            // Parse the stream directly with Newtonsoft for minimal overhead
            using var sr = new StreamReader(response.Content);
            using var jsonReader = new JsonTextReader(sr);

            // Navigate to Documents array
            while (jsonReader.Read())
            {
                if (jsonReader.TokenType == JsonToken.PropertyName &&
                    (string?)jsonReader.Value == "Documents")
                {
                    jsonReader.Read(); // Start array
                    while (jsonReader.Read() && jsonReader.TokenType != JsonToken.EndArray)
                    {
                        if (jsonReader.TokenType == JsonToken.StartObject)
                        {
                            long? id = null;
                            while (jsonReader.Read() && jsonReader.TokenType != JsonToken.EndObject)
                            {
                                if (jsonReader.TokenType == JsonToken.PropertyName &&
                                    (string?)jsonReader.Value == _idField)
                                {
                                    jsonReader.Read();
                                    if (jsonReader.TokenType == JsonToken.Integer)
                                        id = (long)jsonReader.Value!;
                                    else if (jsonReader.TokenType == JsonToken.String &&
                                             long.TryParse((string?)jsonReader.Value, out var parsed))
                                        id = parsed;
                                }
                                else
                                {
                                    jsonReader.Skip();
                                }
                            }
                            if (id.HasValue) ids.Add(id.Value);
                        }
                    }
                    break;
                }
            }
        }
        return (ids, totalRU);
    }

    public void Dispose()
    {
        _client?.Dispose();
        GC.SuppressFinalize(this);
    }
}
