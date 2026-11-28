package EvolutionaryOptimizers.org;

import Attack_Defence_Graph.org.AttackDefenceGraph;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.function.DoublePredicate;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Searches attack paths for each entry-and-asset pair using a genetic algorithm.
 */
public class ConcurrentAttack {
    private static final int MIN_PATH_LENGTH_EXCLUSIVE = 2;
    private final double[][] adjMatrix;
    private final double[] assetLossVec;
    private final int popSize;
    private final double mutationRate;
    private final double selectionProportion;
    private final int maxIter;

    /**
     * Creates a generator with the specified search parameters.
     *
     * @param adjMatrix           edge-investment matrix
     * @param assetLossVec        node losses, with index {@code k - 1} belonging to node {@code k}
     * @param populationSize      initial paths per search
     * @param mutationRate        mutation probability in [0, 1]
     * @param selectionProportion fraction of top paths retained, in [0, 1]
     * @param maxIter             number of generations
     * @throws IllegalArgumentException if any argument is invalid
     */
    public ConcurrentAttack(double[][] adjMatrix, double[] assetLossVec, int populationSize, double mutationRate, double selectionProportion, int maxIter) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }

        if (assetLossVec == null) {
            throw new IllegalArgumentException("The asset loss vector is null");
        }

        if (populationSize <= 0) {
            throw new IllegalArgumentException("The population size must be a positive integer");
        }

        requireProbability(mutationRate, "The mutation rate");
        requireProbability(selectionProportion, "The selection proportion");

        if (maxIter < 0) {
            throw new IllegalArgumentException("The max iteration must be a non-negative integer");
        }

        this.adjMatrix = adjMatrix;
        this.assetLossVec = assetLossVec;
        this.popSize = populationSize;
        this.mutationRate = mutationRate;
        this.selectionProportion = selectionProportion;
        this.maxIter = maxIter;
    }

    /**
     * Finds the best path for each entry-and-asset pair.
     *
     * @return asset node to one best path per entry; assets without a qualifying path are omitted
     */
    public HashMap<Integer, ArrayList<List<List<Integer>>>> getTop_1_Paths() {
        List<Integer> assets = assetNodes();

        return entryNodes().parallelStream()
                .flatMap(entry -> assets.stream()
                        .map(asset -> Map.entry(asset, findBestPath(entry, asset))))
                .filter(assetAndPath -> assetAndPath.getValue().size() > MIN_PATH_LENGTH_EXCLUSIVE)
                .collect(Collectors.groupingBy(
                        Map.Entry::getKey,
                        HashMap::new,
                        Collectors.mapping(
                                assetAndPath -> Collections.singletonList(assetAndPath.getValue()),
                                Collectors.toCollection(ArrayList::new))));
    }

    /**
     * Finds distinct paths from each search's final population.
     *
     * @return asset node to distinct paths per entry; empty results are omitted
     */
    public HashMap<Integer, ArrayList<List<List<Integer>>>> getAllPaths() {
        List<Integer> assets = assetNodes();

        return entryNodes().parallelStream()
                .flatMap(entry -> assets.stream()
                        .map(asset -> Map.entry(asset, findAllPaths(entry, asset))))
                .filter(assetAndPaths -> !assetAndPaths.getValue().isEmpty())
                .collect(Collectors.groupingBy(
                        Map.Entry::getKey,
                        HashMap::new,
                        Collectors.mapping(Map.Entry::getValue, Collectors.toCollection(ArrayList::new))));
    }

    /**
     * Returns the best path found for one entry-and-asset pair.
     */
    private List<Integer> findBestPath(int entry, int asset) {
        return runGeneticAlgorithm(entry, asset).getBestCurrent();
    }

    /**
     * Returns distinct final-generation paths longer than two nodes.
     */
    private List<List<Integer>> findAllPaths(int entry, int asset) {
        return runGeneticAlgorithm(entry, asset).getLastGeneration().stream()
                .filter(path -> path.size() > MIN_PATH_LENGTH_EXCLUSIVE)
                .distinct()
                .collect(Collectors.toCollection(ArrayList::new));
    }

    /**
     * Generates initial paths and evolves them for one node pair.
     *
     * @return the completed genetic algorithm
     */
    private GeneticAlgorithm runGeneticAlgorithm(int entry, int asset) {
        List<List<Integer>> initialPaths = new AttackDefenceGraph(adjMatrix).initialPopulation(entry, asset, popSize);

        GeneticAlgorithm engine = new GeneticAlgorithm(adjMatrix,
                assetLossVec,
                initialPaths,
                mutationRate,
                selectionProportion,
                maxIter);

        engine.StartOptimization();

        return engine;
    }

    /** @return 1-based nodes with positive loss */
    private List<Integer> assetNodes() {
        return nodesWhereLoss(loss -> loss > 0);
    }

    /** @return 1-based nodes without positive loss */
    private List<Integer> entryNodes() {
        return nodesWhereLoss(loss -> !(loss > 0));
    }

    /** Returns node IDs whose losses satisfy the supplied condition. */
    private List<Integer> nodesWhereLoss(DoublePredicate condition) {
        return IntStream.rangeClosed(1, assetLossVec.length)
                .filter(node -> condition.test(assetLossVec[node - 1]))
                .boxed()
                .toList();
    }

    /** Validates that a value is a probability. */
    private static void requireProbability(double value, String name) {
        if (value < 0 || value > 1) {
            throw new IllegalArgumentException(name + " must lie in [0,1]");
        }
    }
}