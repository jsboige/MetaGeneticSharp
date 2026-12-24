# MetaGeneticSharp.Infrastructure

The infrastructure layer of [MetaGeneticSharp](https://github.com/jsboige/MetaGeneticSharp): image helpers (`DirectBitmap`, `ImageExtensions`) and extension methods, built on GeneticSharp.

**This package replaces the `GeneticSharp` packages: do not install it side by side with them.** It embeds the `GeneticSharp.Infrastructure.Framework` assembly it needs, under the same assembly name, and declares no dependency on any `GeneticSharp` package.

## Install

```bash
dotnet add package MetaGeneticSharp.Infrastructure
```

The three packages of the set are published together: `MetaGeneticSharp.Infrastructure`, `MetaGeneticSharp.Domain` and `MetaGeneticSharp.Extensions`.

## Licence

MIT. This package embeds the `GeneticSharp.Infrastructure.Framework` assembly, Copyright (c) 2013 Diego Giacomelli, MIT licensed — the upstream licence travels with the package (`GeneticSharp/LICENSE`).
