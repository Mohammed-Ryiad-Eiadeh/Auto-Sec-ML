package GraphAnalysisMethods.org;

import org.jgrapht.graph.DefaultDirectedWeightedGraph;
import org.jgrapht.graph.DefaultWeightedEdge;

import java.util.stream.IntStream;

/**
 * Converts an edge-investment matrix to a weighted directed graph.
 */
public class PrepareGraph {

    private final double[][] adjMatrix;

    /**
     * @param adjMatrix adjacency matrix containing edge investments
     * @throws IllegalArgumentException if the matrix is {@code null}
     */
    public PrepareGraph(double[][] adjMatrix) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        this.adjMatrix = adjMatrix;
    }

    /**
     * Builds a graph with one vertex per matrix node.
     *
     * @return directed graph with 0-based vertices and {@code exp(-investment)} edge weights
     */
    public DefaultDirectedWeightedGraph<Integer, DefaultWeightedEdge> getGraph() {
        DefaultDirectedWeightedGraph<Integer, DefaultWeightedEdge> graph =
                new DefaultDirectedWeightedGraph<>(DefaultWeightedEdge.class);
        int numberOfNodes = adjMatrix[0].length;

        IntStream.range(0, numberOfNodes).forEach(graph::addVertex);

        IntStream.range(0, adjMatrix.length).forEach(source ->
                IntStream.range(0, numberOfNodes)
                        .filter(target -> adjMatrix[source][target] > 0)
                        .forEach(target -> graph.setEdgeWeight(
                                graph.addEdge(source, target),
                                Math.exp(-adjMatrix[source][target]))));
        return graph;
    }
}