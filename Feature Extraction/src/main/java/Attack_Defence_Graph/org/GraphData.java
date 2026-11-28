package Attack_Defence_Graph.org;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Loads graph edge investments and node losses from a text file.
 */
public class GraphData {
    private static final Pattern WHITESPACE = Pattern.compile("\\s+");
    private static final double DEFAULT_EDGE_INVESTMENT = 1;
    private Defenders[][] defenders;
    private int numOfEdges;
    private double[] assetLossVector;

    /**
     * Loads the graph matrix, edge count, and node losses from a file.
     *
     * @param graphPath input file path
     */
    public GraphData(Path graphPath) {
        try {
            List<String> lines = Files.readAllLines(graphPath);
            int numberOfNodes = Integer.parseInt(tokens(lines.getFirst())[0]);

            defenders = new Defenders[numberOfNodes][numberOfNodes];
            Arrays.stream(defenders).forEach(row -> Arrays.setAll(row, col -> new Defenders(0)));

            IntStream.range(1, lines.size() - 1)
                    .mapToObj(lines::get)
                    .forEach(this::readEdge);

            numOfEdges = (int) Arrays.stream(defenders)
                    .flatMap(Arrays::stream)
                    .filter(defender -> defender.totalInvest() > 0)
                    .count();

            assetLossVector = Arrays.stream(tokens(lines.getLast()))
                    .skip(1)
                    .mapToDouble(Double::parseDouble)
                    .toArray();
        } catch (IOException ex) {
            ex.printStackTrace();
        }
    }

    /**
     * Returns the loaded node-loss vector.
     *
     * @return losses indexed so that {@code k - 1} corresponds to node {@code k}
     */
    public double[] getNodeAssetsLossValues() {
        return assetLossVector;
    }

    /**
     * Converts defenders to an edge-investment matrix.
     *
     * @param defenders matrix indexed by zero-based source and destination positions
     * @return matrix where {@code [i][j]} is the investment on edge {@code i + 1 -> j + 1}
     * @throws IllegalArgumentException if {@code defenders} is {@code null}
     */
    public double[][] getAdjacencyMatrix(Defenders[][] defenders) {
        if (defenders == null) {
            throw new IllegalArgumentException("The defenders are null!");
        }

        return Arrays.stream(defenders)
                .map(row -> Arrays.stream(row).mapToDouble(Defenders::totalInvest).toArray())
                .toArray(double[][]::new);
    }

    /**
     * Prints the investment matrix with values rounded to two decimals.
     *
     * @param adjacencyMatrix matrix to display
     * @throws IllegalArgumentException if the matrix is {@code null}
     */
    public void DisplayTheAdjacencyMatrix(double[][] adjacencyMatrix) {
        if (adjacencyMatrix == null) {
            throw new IllegalArgumentException("The matrix of investments are null!");
        }

        System.out.println("The adjacent matrix of the investments as weights:");
        Arrays.stream(adjacencyMatrix)
                .map(row -> Arrays.stream(row)
                        .mapToObj(value -> roundToTwoDecimals(value) + "\t")
                        .collect(Collectors.joining()))
                .forEach(System.out::println);
    }

    /**
     * Sums losses for all nodes visited on a path.
     *
     * @param attackPath       visited node IDs (1-based)
     * @param assetsLossValues loss values indexed by zero-based node position
     * @return total loss along the path
     * @throws IllegalArgumentException if either argument is {@code null}
     */
    public double getValueOfLoss(List<Integer> attackPath, double[] assetsLossValues) {
        if (attackPath == null) {
            throw new IllegalArgumentException("The solution is null!");
        }
        if (assetsLossValues == null) {
            throw new IllegalArgumentException("The loss vector is null!");
        }
        return attackPath.stream()
                .mapToDouble(node -> assetsLossValues[node - 1])
                .reduce(0.0, Double::sum);
    }

    /**
     * Returns the loaded defender matrix.
     *
     * @return defender for edge {@code i + 1 -> j + 1} at {@code [i][j]}
     */
    public Defenders[][] getAttackDefenceGraph() {
        return defenders;
    }

    /**
     * Returns the number of loaded edges.
     *
     * @return count of matrix entries with positive investment
     */
    public int getNumberOfEdges() {
        return numOfEdges;
    }

    /**
     * Parses an edge line and stores its investment. Lines outside the two- or three-token
     * format are ignored; malformed values may fail during parsing or indexing.
     */
    private void readEdge(String line) {
        String[] parts = tokens(line);
        int row = Integer.parseInt(parts[0]) - 1;
        int col = Integer.parseInt(parts[1]) - 1;

        switch (parts.length) {
            case 2 -> defenders[row][col] = new Defenders(DEFAULT_EDGE_INVESTMENT);
            case 3 -> defenders[row][col] = new Defenders(Double.parseDouble(parts[2]));
            default -> { }
        }
    }

    /** Splits a line on whitespace. */
    private static String[] tokens(String line) {
        return WHITESPACE.split(line);
    }

    /** Rounds a value to two decimal places for display. */
    private static double roundToTwoDecimals(double value) {
        return Math.round(value * 100) / 100.0;
    }
}
