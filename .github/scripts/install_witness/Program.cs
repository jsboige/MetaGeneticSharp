// Temoin d'installation : porte de publication de ce depot.
//
// Un projet console NEUF restaure les trois paquets MetaGeneticSharp depuis une source
// locale et appelle `RankOneUpdate`, la propriete qui n'existe que dans ce fork (carnet
// MGS-07e). `.github/scripts/run_install_witness.py` copie ce fichier tel quel dans ce
// projet neuf : il ne doit rien referencer hors des paquets publies et de leurs
// dependances declarees.
//
// Le temoin prouve aussi la decision d'empaquetage du 24/12 : les types GeneticSharp sont
// charges depuis des assemblages EMBARQUES dans les paquets MetaGeneticSharp -- memes noms
// d'assemblages qu'amont, aucun paquet `GeneticSharp` installe a cote -- et chacun des trois
// paquets est exerce par un de ses propres types.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using GeneticSharp;
using GeneticSharp.Extensions;
using MetaGeneticSharp;

internal static class Program
{
    /// <summary>
    ///   Critere de convergence du CMA-ES sur Sphere(5) : la somme des carres du meilleur
    ///   individu doit tomber sous cette valeur. Mesure par ce temoin (graine 12345,
    ///   80 generations) : 7,9e-13 avec le rank-one desactive, 1,9e-13 avec le rank-one
    ///   active. Le seuil reste celui de la keystone du depot, 1e-8.
    /// </summary>
    private const double ConvergedBelow = 1e-8;

    private static int Main()
    {
        var failures = new List<string>();

        try
        {
            ProveTheAssemblies(failures);
            ProveTheEmbeddedUpstream(failures);
            RunCmaEs(failures, rankOneUpdate: false);
            RunCmaEs(failures, rankOneUpdate: true);
        }
        catch (Exception error)
        {
            failures.Add($"exception non geree {error.GetType().Name} : {error.Message}");
        }

        foreach (string failure in failures)
        {
            Console.WriteLine($"ECHEC : {failure}");
        }

        if (failures.Count > 0)
        {
            Console.WriteLine($"WITNESS FAILED ({failures.Count} echec(s))");
            return 1;
        }

        Console.WriteLine("WITNESS OK");
        return 0;
    }

    /// <summary>
    ///   Chaque paquet est exerce par un type qui lui appartient, et l'assemblage charge
    ///   doit venir du dossier de ce paquet -- pas d'un paquet `GeneticSharp` a cote.
    /// </summary>
    private static void ProveTheAssemblies(List<string> failures)
    {
        ExpectFromPackage(failures, typeof(CovarianceMatrixAdaptationEvolutionStrategy),
            "MetaGeneticSharp.Domain", "MetaGeneticSharp.Domain", "assemblage du fork");
        ExpectFromPackage(failures, typeof(ShiftedFitness),
            "MetaGeneticSharp.Extensions", "MetaGeneticSharp.Extensions", "assemblage du fork");
        ExpectFromPackage(failures, typeof(GeneticSharp.Infrastructure.Framework.Images.DirectBitmap),
            "MetaGeneticSharp.Infrastructure", "MetaGeneticSharp.Infrastructure", "assemblage du fork");
    }

    /// <summary>
    ///   Les trois assemblages amont sont charges depuis les paquets qui les embarquent :
    ///   c'est la decision du 24/12, verifiee a l'execution et non a la lecture du nuspec.
    /// </summary>
    private static void ProveTheEmbeddedUpstream(List<string> failures)
    {
        ExpectFromPackage(failures, typeof(Gene),
            "GeneticSharp.Domain", "MetaGeneticSharp.Domain", "assemblage amont embarque");
        ExpectFromPackage(failures, typeof(FunctionBuilderFitness),
            "GeneticSharp.Extensions", "MetaGeneticSharp.Extensions", "assemblage amont embarque");
        ExpectFromPackage(failures, typeof(GeneticSharp.EnumerableExtensions),
            "GeneticSharp.Infrastructure.Framework", "MetaGeneticSharp.Infrastructure", "assemblage amont embarque");

        // NCalc : l'assemblage amont embarque l'utilise au runtime (FunctionBuilderFitness
        // parse une expression). Si la dependance declaree manquait, l'appel echouerait ici.
        // Les noms de parametres sont ceux de l'assemblage amont ("A", "B", ...).
        var input = new FunctionBuilderInput(new double[] { 2.0, 3.0 }, 5.0);
        var fitness = new FunctionBuilderFitness(input);
        string[] parameterNames = FunctionBuilderChromosome.GetParameterNames(2);
        double result = fitness.GetFunctionResult($"{parameterNames[0]} + {parameterNames[1]}", input);
        if (Math.Abs(result - 5.0) > 1e-12)
        {
            failures.Add($"NCalc : la somme valait {result} au lieu de 5");
        }

        // L'assemblage amont de l'infrastructure : une extension y est appelee.
        double sum = 0.0;
        new[] { 1.0, 2.0, 3.0 }.Each(value => sum += value);
        if (Math.Abs(sum - 6.0) > 1e-12)
        {
            failures.Add($"EnumerableExtensions : la somme valait {sum} au lieu de 6");
        }
    }

    /// <summary>
    ///   Le CMA-ES du fork tourne de bout en bout sur Sphere(5), dans les deux regimes du
    ///   rank-one : c'est le comportement de `RankOneUpdate` que le temoin doit voir.
    /// </summary>
    private static void RunCmaEs(List<string> failures, bool rankOneUpdate)
    {
        var strategy = new CovarianceMatrixAdaptationEvolutionStrategy
        {
            MaxGenerations = 80,
            RankOneUpdate = rankOneUpdate,
        };
        strategy.SetGeometricConverter(new GeometricConverter<double>
        {
            GeneToDoubleConverter = (_, value) => value,
            DoubleToGeneConverter = (_, value) => value,
        });

        BasicRandomization.ResetSeed(12345);
        var previous = RandomizationProvider.Current;
        RandomizationProvider.Current = new BasicRandomization();
        try
        {
            var chromosome = new RandomDoubleChromosome(-10.0, 10.0, 5);
            var fitness = new FuncFitness(candidate =>
            {
                var values = ((RandomDoubleChromosome)candidate).GetDoubleValues();
                double sumOfSquares = 0.0;
                for (int i = 0; i < values.Length; i++)
                {
                    sumOfSquares += values[i] * values[i];
                }

                return -sumOfSquares;
            });

            var population = new MetaPopulation(30, 30, chromosome);
            var algorithm = new MetaGeneticAlgorithm(
                population,
                fitness,
                new EliteSelection(),
                new UniformCrossover(0.5f),
                new UniformMutation(true),
                strategy.Build())
            {
                Termination = new GenerationNumberTermination(80),
            };

            algorithm.Start();

            double sumOfSquares = -algorithm.BestChromosome!.Fitness!.Value;
            Console.WriteLine($"rank-one {rankOneUpdate} : somme des carres = {sumOfSquares:E3}");

            if (algorithm.GenerationsNumber != 80)
            {
                failures.Add($"rank-one {rankOneUpdate} : {algorithm.GenerationsNumber} generation(s) au lieu de 80");
            }

            if (algorithm.State != GeneticAlgorithmState.TerminationReached)
            {
                failures.Add($"rank-one {rankOneUpdate} : etat {algorithm.State} au lieu de TerminationReached");
            }

            if (sumOfSquares > ConvergedBelow)
            {
                failures.Add(
                    $"rank-one {rankOneUpdate} : somme des carres {sumOfSquares:E3} au-dessus du seuil {ConvergedBelow:E3}");
            }
        }
        finally
        {
            RandomizationProvider.Current = previous;
        }
    }

    /// <summary>
    ///   Verifie que <paramref name="type"/> est charge depuis l'assemblage attendu. D'ou il
    ///   vient exactement (le paquet qui l'embarque) est verifie par le temoin lui-meme, sur
    ///   le graphe de restauration et sur les octets du fichier copie dans la sortie.
    /// </summary>
    private static void ExpectFromPackage(
        List<string> failures,
        Type type,
        string assemblyName,
        string packageId,
        string role)
    {
        Assembly assembly = type.Assembly;
        string loaded = assembly.GetName().Name ?? string.Empty;
        Console.WriteLine($"{loaded} <- {assembly.Location}");

        if (loaded != assemblyName)
        {
            failures.Add(
                $"assemblage {loaded} au lieu de {assemblyName} ({role}, paquet attendu {packageId})");
        }
    }
}

/// <summary>
///   Un chromosome dont chaque gene est tire au hasard dans [min, max] a la creation, comme
///   dans les tests du depot : la population initiale est diverse.
/// </summary>
internal sealed class RandomDoubleChromosome : ChromosomeBase
{
    private readonly double _min;
    private readonly double _max;

    public RandomDoubleChromosome(double min, double max, int length)
        : base(length)
    {
        _min = min;
        _max = max;
        var random = RandomizationProvider.Current;
        for (int i = 0; i < Length; i++)
        {
            ReplaceGene(i, new Gene(_min + random.GetDouble() * (_max - _min)));
        }
    }

    public override IChromosome CreateNew() => new RandomDoubleChromosome(_min, _max, Length);

    public override Gene GenerateGene(int geneIndex) =>
        new Gene(_min + RandomizationProvider.Current.GetDouble() * (_max - _min));

    public double[] GetDoubleValues() => GetGenes().Select(g => (double)g.Value).ToArray();
}
