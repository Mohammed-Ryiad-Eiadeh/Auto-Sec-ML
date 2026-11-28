package GraphAnalysisMethods.org;

import org.jgrapht.alg.flow.DinicMFImpl;
import org.jgrapht.graph.DefaultDirectedWeightedGraph;
import org.jgrapht.graph.DefaultWeightedEdge;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.function.DoublePredicate;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Finds minimum-cut edges between entry nodes and graph assets.
 */
public class MinCutEdges {

    private final double[][] adjMatrix;
    private final double[] assetLossVec;

    /**
     * @param adjMatrix  edge-investment matrix
     * @param lossVector node losses, with index {@code k - 1} belonging to node {@code k}
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public MinCutEdges(double[][] adjMatrix, double[] lossVector) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        if (lossVector == null) {
            throw new IllegalArgumentException("The loss vector is null");
        }
        this.adjMatrix = adjMatrix;
        this.assetLossVec = lossVector;
    }

    /**
     * Computes min-cut edges for every entry-and-asset pair.
     *
     * @return asset node to its cut edges; an edge may appear once per entry, and the map is empty
     *         when there are no entry nodes
     */
    public HashMap<Integer, ArrayList<MCEdge>> getMinCutEdges() {
        DefaultDirectedWeightedGraph<Integer, DefaultWeightedEdge> graph = new PrepareGraph(adjMatrix).getGraph();
        DinicMFImpl<Integer, DefaultWeightedEdge> maxFlow = new DinicMFImpl<>(graph);

        List<Integer> assets = nodesWhereLoss(loss -> loss > 0);
        List<Integer> entries = nodesWhereLoss(loss -> !(loss > 0));

        HashMap<Integer, ArrayList<MCEdge>> minCutEdges = new HashMap<>();
        if (entries.isEmpty()) {
            return minCutEdges;
        }
        assets.forEach(asset -> minCutEdges.put(asset, entries.stream()
                .flatMap(entry -> cutEdgesBetween(graph, maxFlow, entry, asset).stream())
                .collect(Collectors.toCollection(ArrayList::new))));
        return minCutEdges;
    }

    /**
     * Computes one cut and converts its edges to 1-based node IDs.
     * The result is copied before the next computation replaces the algorithm state.
     */
    private static List<MCEdge> cutEdgesBetween(DefaultDirectedWeightedGraph<Integer, DefaultWeightedEdge> graph,
                                                DinicMFImpl<Integer, DefaultWeightedEdge> maxFlow,
                                                int entry, int asset) {
        maxFlow.calculateMinCut(entry - 1, asset - 1);
        return maxFlow.getCutEdges().stream()
                .map(edge -> new MCEdge(graph.getEdgeSource(edge) + 1, graph.getEdgeTarget(edge) + 1))
                .toList();
    }

    /**
     * @return 1-based nodes whose loss satisfies the condition
     */
    private List<Integer> nodesWhereLoss(DoublePredicate condition) {
        return IntStream.rangeClosed(1, adjMatrix.length)
                .filter(node -> condition.test(assetLossVec[node - 1]))
                .boxed()
                .toList();
    }

    /**
     * Represents a directed edge between 1-based node IDs.
     */
    public static class MCEdge {
        private final int start;
        private final int end;

        /** Creates an edge between the supplied node IDs. */
        public MCEdge(int start, int end) {
            this.start = start;
            this.end = end;
        }

        /** @return source node ID (1-based) */
        public int GetStart() {
            return start;
        }

        /** @return target node ID (1-based) */
        public int GetEnd() {
            return end;
        }

        /** Returns this edge as a source-to-target string. */
        @Override
        public String toString() {
            return start + " -> " + end;
        }
    }
}