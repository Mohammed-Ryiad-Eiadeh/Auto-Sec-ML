package Attack_Defence_Graph.org;

import java.util.List;
import java.util.stream.IntStream;

/**
 * Calculates attack-path costs using edge investments and destination-node losses.
 */
public class CostFunction {
    private final double[][] investmentMatrix;
    private final double[] assetLosses;

    /**
     * Creates a calculator for the graph and node losses.
     *
     * @param adjMatrix edge-investment matrix
     * @param assetLoss node losses, where index {@code k - 1} belongs to node {@code k}
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public CostFunction(double[][] adjMatrix, double[] assetLoss) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        if (assetLoss == null) {
            throw new IllegalArgumentException("The asset loss vector is null");
        }
        this.investmentMatrix = adjMatrix;
        this.assetLosses = assetLoss;
    }

    /**
     * Sums the edge costs along an attack path.
     *
     * @param attackPath node IDs in path order (1-based)
     * @return total edge cost, or {@code 0} for paths shorter than two nodes
     * @throws IllegalArgumentException if {@code attackPath} is {@code null}
     */
    public double computeCost(List<Integer> attackPath) {
        if (attackPath == null) {
            throw new IllegalArgumentException("The solution is null!");
        }
        return IntStream.range(0, attackPath.size() - 1)
                .mapToDouble(step -> edgeCost(attackPath.get(step), attackPath.get(step + 1)))
                .reduce(0.0, Double::sum);
    }

    /**
     * Calculates the cost of one edge to its destination.
     *
     * @param fromNode source node ID (1-based)
     * @param toNode   destination node ID (1-based)
     * @return {@code exp(-investment) * destination loss}
     */
    private double edgeCost(int fromNode, int toNode) {
        return Math.exp(-investmentMatrix[fromNode - 1][toNode - 1]) * assetLosses[toNode - 1];
    }
}