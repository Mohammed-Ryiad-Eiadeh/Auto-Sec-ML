package StoreEmbeddings.org;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.stream.Collectors;

/**
 * Writes graph embeddings to a CSV file.
 */
public interface SaveEmbeddings {

    /**
     * Writes graph embeddings to Embeddings.csv in the working directory.
     * Format: header line, then one row per graph as {@code graphId,v1,v2,...,vn}.
     *
     * @param Map_Graph_To_Features graph ID -> embedding values
     * @param Feature_Names         CSV header line
     */
    static void storeGraphEmbeddings(HashMap<String, ArrayList<Object>> Map_Graph_To_Features, String Feature_Names) {
        try (BufferedWriter bufferedWriter = new BufferedWriter(new FileWriter(System.getProperty("user.dir") + "\\Embeddings.csv"))) {
            bufferedWriter.write(Feature_Names);
            bufferedWriter.newLine();

            for (Map.Entry<String, ArrayList<Object>> entry : Map_Graph_To_Features.entrySet()) {
                String value = entry.getValue()
                        .stream()
                        .map(String::valueOf)
                        .collect(Collectors.joining(","));

                bufferedWriter.write(entry.getKey() + "," + value);
                bufferedWriter.newLine();
            }

            bufferedWriter.flush();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
    }
}