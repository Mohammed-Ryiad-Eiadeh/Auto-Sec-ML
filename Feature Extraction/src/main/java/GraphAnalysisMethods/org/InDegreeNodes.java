package GraphAnalysisMethods.org;

import java.util.ArrayList;
import java.util.HashMap;

/**
 * Finds incoming neighbours for graph assets.
 */
public class InDegreeNodes {

    private final double[][] adjMatrix;
    private final double[] assetLossVec;
    private final HashMap<Integer, ArrayList<Integer>> parentsOfAssets = new HashMap<>();

    /**
     * @param adjMatrix       graph matrix; copied for internal use
     * @param assetLossVector node losses, with index {@code k - 1} belonging to node {@code k}
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public InDegreeNodes(double[][] adjMatrix, double[] assetLossVector) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        if (assetLossVector == null) {
            throw new IllegalArgumentException("The asset loss vector is null");
        }
        this.adjMatrix = GraphNeighbours.copyOf(adjMatrix);
        this.assetLossVec = assetLossVector;
    }

    /**
     * Collects parents of assets that have at least one incoming edge.
     *
     * @return asset node to parent IDs in ascending order
     */
    public HashMap<Integer, ArrayList<Integer>> retrieveInDegreeNodes() {
        GraphNeighbours.assetNodes(assetLossVec).forEach(asset -> {
            ArrayList<Integer> parents = GraphNeighbours.parents(adjMatrix, asset);
            if (!parents.isEmpty()) {
                parentsOfAssets.put(asset, parents);
            }
        });
        return parentsOfAssets;
    }
}