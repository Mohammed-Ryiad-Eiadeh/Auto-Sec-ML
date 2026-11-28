package Attack_Defence_Graph.org;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Generates random paths through a directed attack-defence graph.
 */
public class AttackDefenceGraph {
    private static final int NO_NEXT_NODE = -1;
    private static final Random RANDOM = new Random();
    private final int numberOfNodes;
    private final double[][] adjacencyMatrix;

    /**
     * Creates a path generator for the supplied graph matrix.
     *
     * @param adjacencyMatrix directed edge weights; a positive {@code [i][j]} denotes an edge
     *                        from node {@code i + 1} to node {@code j + 1}
     * @throws IllegalArgumentException if {@code adjacencyMatrix} is {@code null}
     */
    public AttackDefenceGraph(double[][] adjacencyMatrix) {
        if (adjacencyMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        this.adjacencyMatrix = adjacencyMatrix;
        this.numberOfNodes = adjacencyMatrix[0].length;
    }

    /** @return mutable outgoing-neighbour lists keyed by 1-based node ID */
    public HashMap<Integer, List<Integer>> graphRepresenter() {
        return IntStream.range(0, numberOfNodes)
                .boxed()
                .collect(Collectors.toMap(
                        row -> row + 1,
                        this::outgoingNeighbours,
                        (first, second) -> first,
                        HashMap::new));
    }

    /**
     * Generates random paths from an entry node to an asset.
     *
     * @param entryNode     starting node (1-based)
     * @param assetNode     destination node (1-based)
     * @param numberOfPaths number of paths to generate; must be positive
     * @return generated paths; a path is empty when no route is found
     * @throws IllegalArgumentException if either node is outside {@code 1..V}, or if
     *                                  {@code numberOfPaths} is less than one
     */
    public List<List<Integer>> initialPopulation(int entryNode, int assetNode, int numberOfPaths) {
        requireValidNode(entryNode, "The attacker's entry node");
        requireValidNode(assetNode, "The asset (sink) node");

        if (numberOfPaths < 1) {
            throw new IllegalArgumentException(
                    "The number of initial solutions must be a positive number (preferably above 10)");
        }

        return IntStream.range(0, numberOfPaths)
                .mapToObj(i -> generateAttackPath(entryNode, assetNode, graphRepresenter()))
                .collect(Collectors.toCollection(ArrayList::new));
    }

    /**
     * Finds one random path using depth-first exploration and backtracking.
     *
     * @param entryNode  start node (1-based)
     * @param assetNode  destination node (1-based)
     * @param neighbours mutable adjacency lists pruned during the search
     * @return the path from entry to target, or an empty list if no route exists
     */
    private List<Integer> generateAttackPath(int entryNode, int assetNode,
                                             Map<Integer, List<Integer>> neighbours) {
        List<Integer> path = new ArrayList<>(List.of(entryNode));

        while (path.getLast() != assetNode) {
            Integer currentNode = path.getLast();
            int nextNode = pickRandomNextNode(path, neighbours.get(currentNode));

            if (nextNode != NO_NEXT_NODE) {
                path.add(nextNode);
                continue;
            }

            neighbours.remove(currentNode);

            if (path.size() <= 1) {
                path.clear();
                break;
            }

            path.remove(currentNode);
            IntStream.range(entryNode, assetNode)
                    .mapToObj(neighbours::get)
                    .filter(Objects::nonNull)
                    .forEach(nodeNeighbours -> nodeNeighbours.remove(currentNode));
        }
        return path;
    }

    /**
     * Selects a random neighbour not already in the path.
     *
     * <p>Visited and selected nodes are removed from {@code candidates} to avoid retrying them.
     *
     * @param path       nodes already visited
     * @param candidates outgoing neighbours, or {@code null} at a dead end
     * @return the selected node, or {@link #NO_NEXT_NODE} if no candidate remains
     */
    private int pickRandomNextNode(List<Integer> path, List<Integer> candidates) {
        if (candidates == null) {
            return NO_NEXT_NODE;
        }
        candidates.removeAll(path);
        if (candidates.isEmpty()) {
            return NO_NEXT_NODE;
        }
        return candidates.remove(RANDOM.nextInt(candidates.size()));
    }

    /**
     * Reads the outgoing neighbours from one matrix row.
     *
     * @param row zero-based source-node index
     * @return mutable list of 1-based destination IDs
     */
    private List<Integer> outgoingNeighbours(int row) {
        return IntStream.range(0, adjacencyMatrix[row].length)
                .filter(col -> adjacencyMatrix[row][col] > 0)
                .map(col -> col + 1)
                .boxed()
                .collect(Collectors.toCollection(ArrayList::new));
    }

    /**
     * Checks that a 1-based node ID belongs to this graph.
     *
     * @param node node ID to validate
     * @param role node role for the error message
     */
    private void requireValidNode(int node, String role) {
        if (node < 1) {
            throw new IllegalArgumentException(
                    role + " must be a positive number: 1, 2, 3, ..., V (V = " + numberOfNodes + ")");
        }
        if (node > numberOfNodes) {
            throw new IllegalArgumentException(
                    role + " must not be above the last node in the system (V = " + numberOfNodes + ")");
        }
    }
}
