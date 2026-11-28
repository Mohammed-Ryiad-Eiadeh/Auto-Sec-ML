package GraphAnalysisMethods.org;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Provides shared utilities for reading graph neighbours and asset nodes.
 */
final class GraphNeighbours {

    /** Prevents instances of this utility class. */
    private GraphNeighbours() { }

    /** @return outgoing neighbours of the node, in ascending order */
    static ArrayList<Integer> children(double[][] matrix, int node) {
        return IntStream.range(0, matrix.length)
                .filter(other -> matrix[node - 1][other] > 0)
                .map(other -> other + 1)
                .boxed()
                .collect(Collectors.toCollection(ArrayList::new));
    }

    /** @return incoming neighbours of the node, in ascending order */
    static ArrayList<Integer> parents(double[][] matrix, int node) {
        return IntStream.range(0, matrix.length)
                .filter(other -> matrix[other][node - 1] > 0)
                .map(other -> other + 1)
                .boxed()
                .collect(Collectors.toCollection(ArrayList::new));
    }

    /** @return 1-based nodes with positive loss, in ascending order */
    static List<Integer> assetNodes(double[] assetLossVec) {
        return IntStream.rangeClosed(1, assetLossVec.length)
                .filter(node -> assetLossVec[node - 1] > 0)
                .boxed()
                .toList();
    }

    /** @return a deep copy of the matrix */
    static double[][] copyOf(double[][] matrix) {
        return Arrays.stream(matrix).map(double[]::clone).toArray(double[][]::new);
    }
}