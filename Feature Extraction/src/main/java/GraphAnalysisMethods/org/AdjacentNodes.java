package GraphAnalysisMethods.org;

import java.util.ArrayList;
import java.util.HashMap;

/** Finds the direct parents and children of graph assets. */
public class AdjacentNodes {
    public static final int CHILDREN = 0;
    public static final int PARENTS = 1;
    private final double[][] adjMatrix;
    private final double[] assetLossVec;
    private final HashMap<Integer, HashMap<Integer, ArrayList<Integer>>> neighboursOfAssets = new HashMap<>();

    /**
     * @param AdjMat          graph matrix; copied for internal use
     * @param assetLossVector node losses, with index {@code k - 1} belonging to node {@code k}
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public AdjacentNodes(double[][] AdjMat, double[] assetLossVector) {
        if (AdjMat == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        if (assetLossVector == null) {
            throw new IllegalArgumentException("The assets loss vector is null");
        }
        this.adjMatrix = GraphNeighbours.copyOf(AdjMat);
        this.assetLossVec = assetLossVector;
    }

    /**
     * Collects direct neighbours for all assets.
     *
     * <p>Assets without neighbours have two empty lists.
     *
     * @return asset node -> parent/child key -> neighbour IDs in ascending order
     */
    public HashMap<Integer, HashMap<Integer, ArrayList<Integer>>> retrieveNodeOfFirstLevelDegree() {
        GraphNeighbours.assetNodes(assetLossVec)
                .forEach(asset -> neighboursOfAssets.put(asset, directNeighbours(asset)));
        return neighboursOfAssets;
    }

    /** @return direct parents and children of the asset */
    private HashMap<Integer, ArrayList<Integer>> directNeighbours(int asset) {
        HashMap<Integer, ArrayList<Integer>> neighbours = new HashMap<>();
        neighbours.put(PARENTS, GraphNeighbours.parents(adjMatrix, asset));
        neighbours.put(CHILDREN, GraphNeighbours.children(adjMatrix, asset));
        return neighbours;
    }
}