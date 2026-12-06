
using System;
using System.Collections.Generic;
using System.Drawing;
using System.IO;

namespace PredictDocEvolution2
{
    internal class Program
    {
        internal static int inputSize = 35 * 35;
        internal static int hiddenSize = 32;
        internal static int outputSize = 4;

        internal static double[][] grandInputs;
        internal static double[][] grandOutputs;

        private static readonly string[] categories =
        {
            "Invoice",
            "Contract",
            "Report",
            "Form"
        };

        static void Main(string[] args)
        {
            try
            {
                if (args.Length < 4)
                {
                    Console.WriteLine(
                        "Usage: PredictDocEvolution1.exe " +
                        "invoice.bmp contract.bmp report.bmp form.bmp " +
                        "[document-to-classify.bmp]");

                    return;
                }

                Console.WriteLine("Loading training documents...");

                grandInputs = new double[4][];
                grandOutputs = new double[4][];

                // Load four training documents

                for (int i = 0; i < 4; i++)
                {
                    grandInputs[i] = LoadImage(args[i]);

                    grandOutputs[i] = new double[outputSize];

                    // One-hot encoding

                    grandOutputs[i][i] = 1.0;

                    Console.WriteLine(
                        "Loaded: " + categories[i]);
                }

                Console.WriteLine();
                Console.WriteLine("Initializing evolution...");

                Evolution evolution = new Evolution(
                    populationSize: 20,
                    inputSize: inputSize,
                    hiddenSize: hiddenSize,
                    outputSize: outputSize);

                // Evolve the neural networks

                NeuralNetwork bestNetwork =
                    evolution.GenerateNeuralNetwork(
                        generations: 100,
                        eliteCount: 4,
                        tournamentSize: 3);

                Console.WriteLine();
                Console.WriteLine("Evolution completed.");

                // Fine-tune using backpropagation

                Console.WriteLine(
                    "Fine-tuning neural network...");

                bestNetwork.Train(
                    grandInputs,
                    grandOutputs,
                    300);

                Console.WriteLine(
                    "Training completed. Loss: " +
                    bestNetwork.NetworkLoss.ToString("F6"));

                Console.WriteLine();

                // Evaluate training predictions

                Console.WriteLine("Training results:");

                for (int i = 0; i < grandInputs.Length; i++)
                {
                    PredictDocument(
                        bestNetwork,
                        grandInputs[i],
                        categories[i]);
                }

                // Classify another document if supplied

                if (args.Length >= 5)
                {
                    Console.WriteLine();
                    Console.WriteLine(
                        "Classifying new document...");

                    double[] newDocument =
                        LoadImage(args[4]);

                    PredictDocument(
                        bestNetwork,
                        newDocument,
                        null);
                }

                Console.WriteLine();
                Console.WriteLine("Finished.");

            }
            catch (Exception ex)
            {
                Console.WriteLine(
                    "Application error: " + ex.Message);

                Console.WriteLine(ex.StackTrace);
            }

            Console.ReadLine();
        }

        private static double[] LoadImage(string path)
        {
            if (!File.Exists(path))
            {
                throw new FileNotFoundException(
                    "Document image not found: " + path);
            }

            using (Bitmap original = new Bitmap(path))
            using (Bitmap blackAndWhite =
                ImagePixelReading.ConvertToBlackAndWhite(original))
            {
                return ImagePixelReading.ConvertToInput(
                    blackAndWhite);
            }
        }

        private static void PredictDocument(
            NeuralNetwork network,
            double[] input,
            string expectedCategory)
        {
            double[] prediction = network.Predict(input);

            int bestIndex = 0;

            for (int i = 1; i < prediction.Length; i++)
            {
                if (prediction[i] > prediction[bestIndex])
                {
                    bestIndex = i;
                }
            }

            Console.WriteLine(
                "Predicted category: " +
                categories[bestIndex]);

            Console.WriteLine(
                "Confidence: " +
                (prediction[bestIndex] * 100).ToString("F2") +
                "%");

            if (expectedCategory != null)
            {
                Console.WriteLine(
                    "Expected category: " +
                    expectedCategory);

                Console.WriteLine(
                    "Correct: " +
                    (categories[bestIndex] == expectedCategory));
            }

            Console.WriteLine("Probabilities:");

            for (int i = 0; i < prediction.Length; i++)
            {
                Console.WriteLine(
                    categories[i] + ": " +
                    (prediction[i] * 100).ToString("F2") +
                    "%");
            }

            Console.WriteLine("-------------------------");
        }
    }
}
