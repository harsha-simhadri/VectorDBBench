using CosmosDBBenchRunner;

// Pre-warm the thread pool for high concurrency
ThreadPool.SetMinThreads(512, 512);

// ΓöÇΓöÇ Load settings ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
var settingsPath = args.Length > 0 ? args[0]
    : Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "setting.json");

// Resolve relative to working directory if not absolute
if (!Path.IsPathRooted(settingsPath))
    settingsPath = Path.GetFullPath(settingsPath);

if (!File.Exists(settingsPath))
{
    Console.Error.WriteLine($"Settings file not found: {settingsPath}");
    Console.Error.WriteLine("Usage: CosmosDBBenchRunner [path/to/setting.json]");
    return 1;
}

Console.WriteLine($"Loading settings from: {settingsPath}");
var settings = Settings.Load(settingsPath);

Console.WriteLine($"  Endpoint:   {settings.CosmosDb.AccountEndpoint}");
Console.WriteLine($"  Database:   {settings.CosmosDb.DatabaseName}");
Console.WriteLine($"  Container:  {settings.CosmosDb.ContainerName}");
Console.WriteLine($"  Index type: {settings.CosmosDb.VectorIndexType}");
Console.WriteLine($"  Dimensions: {settings.CosmosDb.Dimensions}");

// ΓöÇΓöÇ Download / cache test data ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
var loader = new DatasetLoader(settings.Dataset);
var (queryVectors, groundTruth) = await loader.LoadTestDataAsync();

// ΓöÇΓöÇ Connect and run query benchmark ΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇΓöÇ
var runner = new BenchmarkRunner(settings.CosmosDb, settings.Benchmark);
runner.Connect();
await runner.RunQueryBenchmarkAsync(queryVectors, groundTruth);

Console.WriteLine("Benchmark complete.");
return 0;
