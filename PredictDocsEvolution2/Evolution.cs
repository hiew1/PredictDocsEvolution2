using System;
using System.Collections.Generic;
using System.Linq;

namespace PredictDocEvolution2
{
    internal class Evolution
    {
        private readonly int populationSize;
        private readonly int inputSize;
        private readonly int hiddenSize;
        private readonly int outputSize;

        private readonly Random random = new Random();

        private List<NeuralNetwork> population;

        public NeuralNetwork BestNetwork { get; private set; }

        public Evolution(
            int populationSize,
            int inputSize = 1225,
            int hiddenSize = 32,
            int outputSize = 4)
        {
            this.populationSize = populationSize;
            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;
            this.outputSize = outputSize;

            population = new List<NeuralNetwork>();

            for (int i = 0; i < populationSize; i++)
            {
                population.Add(
                    new NeuralNetwork(
                        inputSize,
                        hiddenSize,
                        outputSize));
            }
        }

        private double EvaluateFitness(
            NeuralNetwork network,
            double[][] inputs,
            double[][] outputs)
        {
            double totalLoss = 0;

            for (int i = 0; i < inputs.Length; i++)
            {
                double[] prediction = network.Predict(inputs[i]);

                for (int j = 0; j < outputSize; j++)
                {
                    totalLoss -= outputs[i][j] *
                        Math.Log(Math.Max(prediction[j], 1e-12));
                }
            }

            return totalLoss / inputs.Length;
        }

        private NeuralNetwork TournamentSelection(
            List<NeuralNetwork> sortedPopulation,
            int tournamentSize)
        {
            NeuralNetwork best = null;
            double bestFitness = double.MaxValue;

            for (int i = 0; i < tournamentSize; i++)
            {
                int index = random.Next(sortedPopulation.Count);

                NeuralNetwork candidate = sortedPopulation[index];

                double fitness = candidate.NetworkLoss;

                if (fitness < bestFitness)
                {
                    bestFitness = fitness;
                    best = candidate;
                }
            }

            return best;
        }

        public NeuralNetwork GenerateNeuralNetwork(
            int generations,
            int eliteCount = 4,
            int tournamentSize = 3)
        {
            if (Program.grandInputs == null ||
                Program.grandOutputs == null)
            {
                throw new InvalidOperationException(
                    "Training data has not been initialized.");
            }

            if (Program.grandInputs.Length == 0 ||
                Program.grandInputs.Length !=
                Program.grandOutputs.Length)
            {
                throw new ArgumentException(
                    "Invalid training dataset.");
            }

            eliteCount = Math.Max(
                1,
                Math.Min(eliteCount, populationSize));

            for (int generation = 0;
                 generation < generations;
                 generation++)
            {
                // Evaluate all networks

                foreach (NeuralNetwork network in population)
                {
                    network.NetworkLoss = EvaluateFitness(
                        network,
                        Program.grandInputs,
                        Program.grandOutputs);
                }

                // Sort by lowest loss

                List<NeuralNetwork> sortedPopulation =
                    population
                    .OrderBy(n => n.NetworkLoss)
                    .ToList();

                BestNetwork = sortedPopulation[0];

                if (generation % 10 == 0 ||
                    generation == generations - 1)
                {
                    Console.WriteLine(
                        "Generation: " + generation +
                        " | Best Loss: " +
                        BestNetwork.NetworkLoss.ToString("F6"));
                }

                // Preserve elites

                List<NeuralNetwork> nextGeneration =
                    new List<NeuralNetwork>();

                for (int i = 0; i < eliteCount; i++)
                {
                    nextGeneration.Add(
                        sortedPopulation[i].Clone());
                }

                // Generate offspring

                while (nextGeneration.Count < populationSize)
                {
                    NeuralNetwork parent1 =
                        TournamentSelection(
                            sortedPopulation,
                            tournamentSize);

                    NeuralNetwork parent2 =
                        TournamentSelection(
                            sortedPopulation,
                            tournamentSize);

                    NeuralNetwork child =
                        NeuralNetwork.Crossover(
                            parent1,
                            parent2);

                    double mutationRate = 0.02;
                    double mutationStrength = 0.08;

                    child.Mutate(
                        mutationRate,
                        mutationStrength);

                    nextGeneration.Add(child);
                }

                population = nextGeneration;
            }

            // Evaluate the final generation

            foreach (NeuralNetwork network in population)
            {
                network.NetworkLoss = EvaluateFitness(
                    network,
                    Program.grandInputs,
                    Program.grandOutputs);
            }

            BestNetwork = population
                .OrderBy(n => n.NetworkLoss)
                .First();

            Console.WriteLine(
                "Final best loss: " +
                BestNetwork.NetworkLoss.ToString("F6"));

            return BestNetwork;
        }
    }
}
