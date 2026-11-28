package Main;

import Attack_Defence_Graph.org.GraphData;
import EvolutionaryOptimizers.org.ConcurrentAttack;
import GraphAnalysisMethods.org.MarkovBlanket;
import GraphAnalysisMethods.org.MinCutEdges;
import GraphAnalysisMethods.org.PrepareGraph;
import StoreEmbeddings.org.SaveEmbeddings;
import org.ejml.data.DMatrixRMaj;
import org.ejml.dense.row.NormOps_DDRM;
import org.jgrapht.alg.scoring.BetweennessCentrality;
import org.jgrapht.graph.DefaultWeightedEdge;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;

/**
 * Extracts graph features from dataset files and writes the embeddings.
 * */
public class Main implements SaveEmbeddings {
    static String Feature_Names = "graphId, numNodes, numEdges, numEntries, numAssets," +
            " sumInvestments, avgInvestments, graphSeverity, totalAssetLoss, avgAssetLoss," +
            " sumAssetRanks, avgAssetRank, totalInDegreeEdges, avgInDegreeEdges, totalOutDegreeEdges," +
            " avgOutDegreeEdges, avgAdjacentEdges, totalMB, avgMB, totalMinCutEdges," +
            " avgMinCutEdges, frobeniusNorm, totalAttackPaths, avgAttackPaths";

    static Path folder = Path.of(System.getProperty("user.dir"), "\\Datasets 100 Graphs\\");

    static String File_Name;

    static HashMap<String, ArrayList<Object>> Map_Graph_To_Features = new LinkedHashMap<>();

    /** Extracts features from the configured dataset directory. */
    public static void main(String[] args) {
        if (Files.exists(folder) && Files.isDirectory(folder)) {
            try (DirectoryStream<Path> directoryStream = Files.newDirectoryStream(folder)) {
                for (Path path : directoryStream) {
                    ArrayList<Object> Features = new ArrayList<>();

                    var task = new GraphData(folder.resolve(path.getFileName()));
                    var attackDefenceGraph = task.getAttackDefenceGraph();
                    var AdjMat = task.getAdjacencyMatrix(attackDefenceGraph);
                    var assetLossVec = task.getNodeAssetsLossValues();

                    var sizeOfNodes = AdjMat.length;
                    var sizeOfEdges = task.getNumberOfEdges();
                    var sizeOfEntries = 0;
                    var sizeOfAssets = 0;
                    for (double assetValue : assetLossVec) {
                        if (assetValue > 0) {
                            sizeOfAssets++;
                        } else {
                            sizeOfEntries++;
                        }
                    }
                    Features.add(sizeOfNodes);
                    Features.add(sizeOfEdges);
                    Features.add(sizeOfEntries);
                    Features.add(sizeOfAssets);

                    var sumOfInvestments = sizeOfEdges * Math.exp(-1);
                    var avgSumOfInvestments = sumOfInvestments / sizeOfEdges;
                    var graphSeverity = Math.pow(Math.exp(-1), sizeOfEdges);
                    Features.add(sumOfInvestments);
                    Features.add(avgSumOfInvestments);
                    Features.add(graphSeverity);

                    var totalAssetLoss = Arrays.stream(assetLossVec).filter(i -> i > 0).sum();
                    var avgTotalAssetLoss = totalAssetLoss / sizeOfAssets;
                    Features.add(totalAssetLoss);
                    Features.add(avgTotalAssetLoss);

                    PrepareGraph graphPrep = new PrepareGraph(AdjMat);
                    var graph = graphPrep.getGraph();
                    BetweennessCentrality<Integer, DefaultWeightedEdge> Centrality = new BetweennessCentrality<>(graph);
                    var CentralityScores = Centrality.getScores();
                    var sumOfAssetRank = 0;
                    var numOfIndegreeEdges = 0;
                    var numOfOutDegreeEdges = 0;
                    for (var assetId = 0; assetId < assetLossVec.length; assetId++) {
                        if (assetLossVec[assetId] > 0) {
                            sumOfAssetRank += CentralityScores.get(assetId);
                            numOfIndegreeEdges += graph.inDegreeOf(assetId);
                            numOfOutDegreeEdges += graph.outDegreeOf(assetId);
                        }
                    }
                    var avgSumOfAssetRank = (double) sumOfAssetRank / sizeOfAssets;
                    var avgNumOfIndegreeEdges = (double) numOfIndegreeEdges / sizeOfAssets;
                    var avgNumOfOutDegreeEdges = (double) numOfOutDegreeEdges / sizeOfAssets;
                    var avgNumOfAdjacentEdges = (double) (numOfIndegreeEdges + numOfOutDegreeEdges) / sizeOfAssets;
                    Features.add(sumOfAssetRank);
                    Features.add(avgSumOfAssetRank);
                    Features.add(numOfIndegreeEdges);
                    Features.add(avgNumOfIndegreeEdges);
                    Features.add(numOfOutDegreeEdges);
                    Features.add(avgNumOfOutDegreeEdges);
                    Features.add(avgNumOfAdjacentEdges);

                    MarkovBlanket markovBlanket = new MarkovBlanket(AdjMat, assetLossVec);
                    var MB = markovBlanket.retrieveNodeOfMarkovBlanket();
                    var numOfMB = 0;
                    for (var blanket : MB.entrySet()) {
                        for (var items : blanket.getValue().entrySet()) {
                            numOfMB += items.getValue().size();
                        }
                    }
                    var avgNumOfMB = (double) numOfMB / sizeOfAssets;
                    Features.add(numOfMB);
                    Features.add(avgNumOfMB);

                    MinCutEdges minCutEdges = new MinCutEdges(AdjMat, assetLossVec);
                    var MCEdges = minCutEdges.getMinCutEdges();
                    var numOfMinCutEdges = 0;
                    for (var MC : MCEdges.values()) {
                        numOfMinCutEdges += MC.size();
                    }
                    var avgNumOfMinCutEdges = (double) numOfMinCutEdges / sizeOfAssets;
                    Features.add(numOfMinCutEdges);
                    Features.add(avgNumOfMinCutEdges);

                    var dMat = new DMatrixRMaj();
                    dMat.set(AdjMat);
                    var frobeniusNorm = NormOps_DDRM.normF(dMat);
                    Features.add(frobeniusNorm);

                    var concurrentAttackers = new ConcurrentAttack(AdjMat,
                            assetLossVec,
                            100,
                            0.2,
                            0.4,
                            10);
                    var concurrentAttacks = concurrentAttackers.getAllPaths();

                    var numOfAllPaths = 0;
                    for (var paths : concurrentAttacks.values()) {
                        for (var ignored : paths) {
                            numOfAllPaths++;
                        }
                    }
                    var avgNumOfAllPaths = (double) numOfAllPaths / sizeOfAssets;
                    var avgNumAllPathsToEntries = (double) numOfAllPaths / sizeOfEntries;
                    Features.add(numOfAllPaths);
                    Features.add(avgNumOfAllPaths);

                    File_Name  = path.getFileName().toString();
                    Map_Graph_To_Features.put(File_Name, Features);
                }
            } catch (IOException ioException) {
                ioException.printStackTrace();
            }

            /*for (var entry : Map_Graph_To_Features.entrySet()) {
                System.out.println(entry.getKey() +
                        ", " + entry.getValue()
                        .toString()
                        .replace("[", "")
                        .replace("]", ""));
            }*/

            SaveEmbeddings.storeGraphEmbeddings(Map_Graph_To_Features, Feature_Names);
        }
    }
}