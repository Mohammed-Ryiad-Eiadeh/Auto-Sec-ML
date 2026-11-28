package EvolutionaryOptimizers.org;

import java.util.Arrays;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Calculates fitness scores for attack paths.
 */
public class FitnessFunction {
    private static final double LOSS_WEIGHT = 0.001;
    private final double[][] adjMatrix;
    private final double[] assetLossVec;

    /**
     * Creates a scorer with copies of the graph and loss data.
     *
     * @param adjMatrix    edge-investment matrix
     * @param assetLossVec node losses, with index {@code k - 1} belonging to node {@code k}
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public FitnessFunction(double[][] adjMatrix, double[] assetLossVec) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        if (assetLossVec == null) {
            throw new IllegalArgumentException("The asset vector is null!");
        }
        this.adjMatrix = Arrays.stream(adjMatrix).map(double[]::clone).toArray(double[][]::new);
        this.assetLossVec = assetLossVec.clone();
    }

    /**
     * Scores one attack path using investment and node losses.
     *
     * @param solution path nodes in order (1-based)
     * @return fitness score; larger values favour the attacker
     * @throws IllegalArgumentException if the path is {@code null}
     */
    public double evaluateSolution(List<Integer> solution) {
        if (solution == null) {
            throw new IllegalArgumentException("The solution is null");
        }
        double totalInvestment = IntStream.range(0, solution.size() - 1)
                .mapToDouble(step -> adjMatrix[solution.get(step) - 1][solution.get(step + 1) - 1])
                .reduce(0.0, Double::sum);

        double totalLoss = solution.stream()
                .mapToDouble(node -> assetLossVec[node - 1])
                .reduce(0.0, Double::sum);

        return Math.exp(-totalInvestment) + LOSS_WEIGHT * totalLoss;
    }

    /**
     * Calculates the mean fitness for a set of paths.
     *
     * @param setOfSolutions paths to score
     * @return mean fitness, or {@code NaN} when the set is empty
     * @throws IllegalArgumentException if the set is {@code null}
     */
    public double evaluateAllSolution(List<List<Integer>> setOfSolutions) {
        if (setOfSolutions == null) {
            throw new IllegalArgumentException("The set of solutions is null");
        }
        double totalFitness = setOfSolutions.stream().mapToDouble(this::evaluateSolution).sum();
        return totalFitness / setOfSolutions.size();
    }
}