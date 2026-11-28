package EvolutionaryOptimizers.org;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;
import java.util.stream.IntStream;

/**
 * Evolves a population of attack paths using selection and mutation.
 */
public class GeneticAlgorithm extends FitnessFunction {
    private final double[][] adjMatrix;
    private final List<List<Integer>> population;
    private final double mutationRate;
    private final double selectionProportion;
    private final int maxIter;
    private final double[] convergenceCurve;
    private List<List<Integer>> lastGeneration;
    private List<Integer> bestCurrent;
    private boolean optimizationFinished;

    /**
     * Creates a genetic algorithm for the initial population.
     *
     * @param adjMatrix           edge-investment matrix
     * @param assetLosses         loss value for each node
     * @param population          initial paths; the outer list is copied
     * @param mutationRate        probability of mutating an inner path node, in [0, 1]
     * @param selectionProportion fraction of top paths selected, in [0, 1]
     * @param maxIter             number of generations to run
     * @throws IllegalArgumentException if any argument is invalid
     */
    public GeneticAlgorithm(double[][] adjMatrix, double[] assetLosses, List<List<Integer>> population,
                            double mutationRate, double selectionProportion, int maxIter) {
        super(adjMatrix, assetLosses);

        if (population == null) {
            throw new IllegalArgumentException("The population is null");
        }

        if (mutationRate < 0 || mutationRate > 1) {
            throw new IllegalArgumentException("The mutation rate must lie in [0,1]");
        }

        if (selectionProportion < 0 || selectionProportion > 1) {
            throw new IllegalArgumentException("The selection proportion must lie in [0,1]");
        }

        if (maxIter < 0) {
            throw new IllegalArgumentException("The max iteration must be a non-negative integer");
        }

        this.adjMatrix = adjMatrix;

        this.population = new ArrayList<>(population);

        this.mutationRate = mutationRate;

        this.selectionProportion = selectionProportion;

        this.maxIter = maxIter;

        this.convergenceCurve = new double[maxIter];

        this.lastGeneration = new ArrayList<>();

        this.optimizationFinished = false;
    }

    /**
     * Runs selection and mutation for the configured number of generations.
     */
    public void StartOptimization() {
        for (int generation = 0; generation < maxIter; generation++) {
            selectBestIndividuals();
            population.replaceAll(this::mutate);
            convergenceCurve[generation] = evaluateAllSolution(population);
        }
        optimizationFinished = true;
    }

    /**
     * @return best path recorded during the final selection step
     * @throws IllegalStateException if {@link #StartOptimization} has not been run
     */
    public List<Integer> getBestCurrent() {
        requireFinished();
        return bestCurrent;
    }

    /**
     * @return population from the final generation
     * @throws IllegalStateException if {@link #StartOptimization} has not been run
     */
    public List<List<Integer>> getLastGeneration() {
        requireFinished();
        return lastGeneration;
    }

    /**
     * @return average population fitness for each generation
     * @throws IllegalStateException if {@link #StartOptimization} has not been run
     */
    public double[] getConvergenceCurve() {
        requireFinished();
        return convergenceCurve;
    }

    /**
     * Ranks paths by fitness and replaces the selected leading slots with mutated copies.
     */
    private void selectBestIndividuals() {
        List<ScoredIndividual> ranked = population.stream()
                .map(path -> new ScoredIndividual(path, evaluateSolution(path)))
                .sorted(Comparator.comparingDouble(ScoredIndividual::fitnessScore).reversed())
                .toList();

        int numberToSelect = (int) (population.size() * selectionProportion);
        IntStream.range(0, numberToSelect)
                .forEach(rank -> population.set(rank, mutate(ranked.get(rank).individual())));

        bestCurrent = new ArrayList<>(ranked.getFirst().individual());
        lastGeneration = population;
    }

    /**
     * Tries connected, unused replacement nodes for each selected inner position.
     *
     * <p>The supplied list is updated in place only when the mutant scores higher.
     *
     * @param solution path to mutate
     * @return the same list, containing the better-scoring path
     */
    private List<Integer> mutate(List<Integer> solution) {
        if (solution == null) {
            throw new IllegalArgumentException("The solution is null");
        }
        List<Integer> mutant = new ArrayList<>(solution);

        for (int position = 1; position < mutant.size() - 1; position++) {
            if (ThreadLocalRandom.current().nextDouble() >= mutationRate) {
                continue;
            }
            int firstNode = mutant.getFirst();
            int lastNode = mutant.getLast();
            int previousNode = mutant.get(position - 1);
            int nextNode = mutant.get(position + 1);

            for (int gene : candidateGenes(mutant.get(position), firstNode, lastNode)) {
                boolean fitsBetweenNeighbours = adjMatrix[previousNode - 1][gene - 1] > 0
                        && adjMatrix[nextNode - 1][gene - 1] > 0;
                if (!mutant.contains(gene) && fitsBetweenNeighbours) {
                    mutant.set(position, gene);
                }
            }
        }

        if (evaluateSolution(mutant) > evaluateSolution(solution)) {
            solution.clear();
            solution.addAll(mutant);
        }
        return solution;
    }

    /**
     * Returns outgoing neighbours other than the path endpoints.
     */
    private List<Integer> candidateGenes(int node, int firstNode, int lastNode) {
        return IntStream.range(0, adjMatrix[0].length)
                .filter(col -> adjMatrix[node - 1][col] > 0)
                .map(col -> col + 1)
                .filter(gene -> gene != firstNode && gene != lastNode)
                .boxed()
                .toList();
    }

    /** Ensures the optimization has completed before returning its results. */
    private void requireFinished() {
        if (!optimizationFinished) {
            throw new IllegalStateException("You should start the optimization process first");
        }
    }

    /**
     * Stores a path with its fitness score.
     */
    private record ScoredIndividual(List<Integer> individual, double fitnessScore) { }
}