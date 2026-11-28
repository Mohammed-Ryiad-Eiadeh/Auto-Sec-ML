package GraphAnalysisMethods.org;

import java.util.Arrays;

/**
 * Calculates graph risk from positive edge investments.
 */
public class GraphRisk {

    private final double[][] adjMatrix;

    /**
     * @param adjMatrix adjacency matrix containing edge investments
     * @throws IllegalArgumentException if the matrix is {@code null}
     */
    public GraphRisk(double[][] adjMatrix) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        this.adjMatrix = adjMatrix;
    }

    /**
     * @return sum of {@code exp(-w)} over edges with positive investment
     */
    public double totalRisk() {
        return Arrays.stream(adjMatrix)
                .mapToDouble(this::rowRisk)
                .reduce(0.0, Double::sum);
    }

    /**
     * @return risk from positive investments in the row
     */
    private double rowRisk(double[] row) {
        return Arrays.stream(row, 0, adjMatrix.length)
                .filter(investment -> investment > 0)
                .map(investment -> Math.exp(-investment))
                .sum();
    }
}