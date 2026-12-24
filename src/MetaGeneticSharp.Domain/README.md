# MetaGeneticSharp.Domain

The domain layer of [MetaGeneticSharp](https://github.com/jsboige/MetaGeneticSharp): chromosomes, operators, populations and the metaheuristics layer (CMA-ES, Whale Optimisation, Differential Evolution, ...), built on GeneticSharp.

**This package replaces the `GeneticSharp` packages: do not install it side by side with them.** It embeds the `GeneticSharp.Domain` assembly it needs, under the same assembly name, and declares no dependency on any `GeneticSharp` package.

## Install

```bash
dotnet add package MetaGeneticSharp.Domain
```

The three packages of the set are published together: `MetaGeneticSharp.Infrastructure`, `MetaGeneticSharp.Domain` and `MetaGeneticSharp.Extensions`.

## Licence

MIT. This package embeds the `GeneticSharp.Domain` assembly, Copyright (c) 2013 Diego Giacomelli, MIT licensed — the upstream licence travels with the package (`GeneticSharp/LICENSE`).
