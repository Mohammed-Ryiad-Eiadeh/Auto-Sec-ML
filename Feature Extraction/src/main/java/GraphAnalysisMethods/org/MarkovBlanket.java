package GraphAnalysisMethods.org;

import java.util.ArrayList;
import java.util.HashMap;

/**
 * Builds parent, child, and parents-of-children neighbourhoods for assets.
 */
public class MarkovBlanket {

    public static final String PARENTS = "Parents";

    public static final String CHILDREN = "Children";

    public static final String PARENTS_OF_CHILDREN = "ParentsOfChildren";

    private final double[][] adjMatrix;
    private final double[] assetLossVec;
    private final HashMap<Integer, HashMap<String, ArrayList<Integer>>> blanketOfAssets = new HashMap<>();

    /**
     * @param adjMatrix       graph matrix, copied for internal use
     * @param assetLossVector node losses, copied for internal use
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public MarkovBlanket(double[][] adjMatrix, double[] assetLossVector) {
        if (adjMatrix == null) {
            throw new IllegalArgumentException("The matrix is null!");
        }
        if (assetLossVector == null) {
            throw new IllegalArgumentException("The asset loss vector is null");
        }
        this.adjMatrix = GraphNeighbours.copyOf(adjMatrix);
        this.assetLossVec = assetLossVector.clone();
    }

    /**
     * Builds neighbourhood maps for assets and removes empty lists.
     *
     * @return asset node to parent, child, and parent-of-child lists
     */
    public HashMap<Integer, HashMap<String, ArrayList<Integer>>> retrieveNodeOfMarkovBlanket() {
        GraphNeighbours.assetNodes(assetLossVec)
                .forEach(asset -> blanketOfAssets.put(asset, parentsAndChildren(asset)));

        parentsOfAllChildren().forEach((child, parentsOfChild) -> {
            HashMap<String, ArrayList<Integer>> blanket = blanketOfAssets.get(child);
            if (blanket != null) {
                blanket.put(PARENTS_OF_CHILDREN, parentsOfChild);
            }
        });

        blanketOfAssets.values().forEach(blanket -> blanket.values().removeIf(ArrayList::isEmpty));
        return blanketOfAssets;
    }

    /** @return direct parents and children of the asset */
    private HashMap<String, ArrayList<Integer>> parentsAndChildren(int asset) {
        HashMap<String, ArrayList<Integer>> neighbours = new HashMap<>();
        neighbours.put(PARENTS, GraphNeighbours.parents(adjMatrix, asset));
        neighbours.put(CHILDREN, GraphNeighbours.children(adjMatrix, asset));
        return neighbours;
    }

    /** @return each child ID mapped to its parents */
    private HashMap<Integer, ArrayList<Integer>> parentsOfAllChildren() {
        HashMap<Integer, ArrayList<Integer>> parentsByChild = new HashMap<>();
        blanketOfAssets.values().stream()
                .flatMap(blanket -> blanket.get(CHILDREN).stream())
                .forEach(child -> parentsByChild.put(child, GraphNeighbours.parents(adjMatrix, child)));
        return parentsByChild;
    }
}