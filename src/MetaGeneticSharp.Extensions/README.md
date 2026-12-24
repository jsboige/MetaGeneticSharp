# MetaGeneticSharp.Extensions

The extensions layer of [MetaGeneticSharp](https://github.com/jsboige/MetaGeneticSharp): benchmark functions, the de-bias tooling (`ShiftedFitness`, `RotatedFitness`, `CenterBiasBenchmark`) and the landscape explorer, built on GeneticSharp.

**This package replaces the `GeneticSharp` packages: do not install it side by side with them.** It embeds the `GeneticSharp.Extensions` assembly it needs, under the same assembly name, and declares no dependency on any `GeneticSharp` package.

## Install

```bash
dotnet add package MetaGeneticSharp.Extensions
```

The three packages of the set are published together: `MetaGeneticSharp.Infrastructure`, `MetaGeneticSharp.Domain` and `MetaGeneticSharp.Extensions`.

## Licence

MIT. This package embeds the `GeneticSharp.Extensions` assembly, Copyright (c) 2013 Diego Giacomelli, MIT licensed — the upstream licence travels with the package (`GeneticSharp/LICENSE`).
