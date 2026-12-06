
using System;

namespace PredictDocEvolution2
{
    internal class NeuralNetwork
    {
        private readonly int inputSize;
        private readonly int hiddenSize;
        private readonly int outputSize;

        private double[,] weightsInputHidden;
        private double[,] weightsHiddenOutput;

        private double[] biasesHidden;
        private double[] biasesOutput;

        private double learningRate;
        private readonly Random rand;

        private double networkLoss;

        public double NetworkLoss
        {
            get { return networkLoss; }
            set { networkLoss = value; }
        }

        public double[,] WeightsInputHidden
        {
            get { return weightsInputHidden; }
            set { weightsInputHidden = value; }
        }

        public double[,] WeightsHiddenOutput
        {
            get { return weightsHiddenOutput; }
            set { weightsHiddenOutput = value; }
        }

        public double[] BiasesHidden
        {
            get { return biasesHidden; }
            set { biasesHidden = value; }
        }

        public double[] BiasesOutput
        {
            get { return biasesOutput; }
            set { biasesOutput = value; }
        }

        public NeuralNetwork(
            int inputSize,
            int hiddenSize,
            int outputSize,
            double learningRate = 0.01,
            int seed = -1)
        {
            this.inputSize = inputSize;
            this.hiddenSize = hiddenSize;
            this.outputSize = outputSize;
            this.learningRate = learningRate;

            rand = seed < 0 ? new Random() : new Random(seed);

            weightsInputHidden =
                InitializeMatrix(hiddenSize, inputSize);

            weightsHiddenOutput =
                InitializeMatrix(outputSize, hiddenSize);

            biasesHidden = new double[hiddenSize];
            biasesOutput = new double[outputSize];
        }

        private double[,] InitializeMatrix(int rows, int cols)
        {
            double[,] matrix = new double[rows, cols];

            double scale = Math.Sqrt(2.0 / cols);

            for (int i = 0; i < rows; i++)
            {
                for (int j = 0; j < cols; j++)
                {
                    matrix[i, j] =
                        (rand.NextDouble() * 2.0 - 1.0) * scale;
                }
            }

            return matrix;
        }

        private double ReLU(double x)
        {
            return Math.Max(0, x);
        }

        private double ReLUDerivative(double x)
        {
            return x > 0 ? 1.0 : 0.0;
        }

        private double[] Softmax(double[] logits)
        {
            double max = logits[0];

            for (int i = 1; i < logits.Length; i++)
                max = Math.Max(max, logits[i]);

            double sum = 0;

            double[] result = new double[logits.Length];

            for (int i = 0; i < logits.Length; i++)
            {
                result[i] = Math.Exp(logits[i] - max);
                sum += result[i];
            }

            if (sum == 0)
                return result;

            for (int i = 0; i < result.Length; i++)
                result[i] /= sum;

            return result;
        }

        public double[] Predict(double[] input)
        {
            if (input == null || input.Length != inputSize)
                throw new ArgumentException("Invalid input size.");

            double[] hidden = new double[hiddenSize];

            // Input to hidden layer

            for (int i = 0; i < hiddenSize; i++)
            {
                double sum = biasesHidden[i];

                for (int j = 0; j < inputSize; j++)
                {
                    sum += weightsInputHidden[i, j] * input[j];
                }

                hidden[i] = ReLU(sum);
            }

            // Hidden to output layer

            double[] logits = new double[outputSize];

            for (int i = 0; i < outputSize; i++)
            {
                double sum = biasesOutput[i];

                for (int j = 0; j < hiddenSize; j++)
                {
                    sum += weightsHiddenOutput[i, j] * hidden[j];
                }

                logits[i] = sum;
            }

            return Softmax(logits);
        }

        public double Train(double[] input, double[] target)
        {
            if (input == null || input.Length != inputSize)
                throw new ArgumentException("Invalid input size.");

            if (target == null || target.Length != outputSize)
                throw new ArgumentException("Invalid target size.");

            double[] hidden = new double[hiddenSize];
            double[] hiddenRaw = new double[hiddenSize];

            // Forward propagation

            for (int i = 0; i < hiddenSize; i++)
            {
                double sum = biasesHidden[i];

                for (int j = 0; j < inputSize; j++)
                {
                    sum += weightsInputHidden[i, j] * input[j];
                }

                hiddenRaw[i] = sum;
                hidden[i] = ReLU(sum);
            }

            double[] logits = new double[outputSize];

            for (int i = 0; i < outputSize; i++)
            {
                double sum = biasesOutput[i];

                for (int j = 0; j < hiddenSize; j++)
                {
                    sum += weightsHiddenOutput[i, j] * hidden[j];
                }

                logits[i] = sum;
            }

            double[] output = Softmax(logits);

            // Cross entropy loss

            double loss = 0;

            for (int i = 0; i < outputSize; i++)
            {
                loss -= target[i] *
                    Math.Log(Math.Max(output[i], 1e-12));
            }

            // Backpropagation: output layer

            double[] outputDelta = new double[outputSize];

            for (int i = 0; i < outputSize; i++)
            {
                outputDelta[i] = output[i] - target[i];
            }

            // Backpropagation: hidden layer

            double[] hiddenDelta = new double[hiddenSize];

            for (int i = 0; i < hiddenSize; i++)
            {
                double error = 0;

                for (int j = 0; j < outputSize; j++)
                {
                    error += weightsHiddenOutput[j, i] *
                             outputDelta[j];
                }

                hiddenDelta[i] =
                    error * ReLUDerivative(hiddenRaw[i]);
            }

            // Update output weights

            for (int i = 0; i < outputSize; i++)
            {
                for (int j = 0; j < hiddenSize; j++)
                {
                    weightsHiddenOutput[i, j] -=
                        learningRate * outputDelta[i] * hidden[j];
                }

                biasesOutput[i] -=
                    learningRate * outputDelta[i];
            }

            // Update input weights

            for (int i = 0; i < hiddenSize; i++)
            {
                for (int j = 0; j < inputSize; j++)
                {
                    weightsInputHidden[i, j] -=
                        learningRate * hiddenDelta[i] * input[j];
                }

                biasesHidden[i] -=
                    learningRate * hiddenDelta[i];
            }

            networkLoss = loss;

            return loss;
        }

        public void Train(
            double[][] inputs,
            double[][] targets,
            int epochs)
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                double totalLoss = 0;

                for (int i = 0; i < inputs.Length; i++)
                {
                    totalLoss += Train(inputs[i], targets[i]);
                }

                networkLoss = totalLoss / inputs.Length;
            }
        }

        public NeuralNetwork Clone()
        {
            NeuralNetwork clone = new NeuralNetwork(
                inputSize,
                hiddenSize,
                outputSize,
                learningRate);

            Array.Copy(
                weightsInputHidden,
                clone.weightsInputHidden,
                weightsInputHidden.Length);

            Array.Copy(
                weightsHiddenOutput,
                clone.weightsHiddenOutput,
                weightsHiddenOutput.Length);

            Array.Copy(
                biasesHidden,
                clone.biasesHidden,
                biasesHidden.Length);

            Array.Copy(
                biasesOutput,
                clone.biasesOutput,
                biasesOutput.Length);

            clone.networkLoss = networkLoss;

            return clone;
        }

        public void Mutate(
            double mutationRate,
            double mutationStrength)
        {
            for (int i = 0; i < hiddenSize; i++)
            {
                for (int j = 0; j < inputSize; j++)
                {
                    if (rand.NextDouble() < mutationRate)
                    {
                        weightsInputHidden[i, j] +=
                            (rand.NextDouble() * 2 - 1) *
                            mutationStrength;
                    }
                }

                if (rand.NextDouble() < mutationRate)
                {
                    biasesHidden[i] +=
                        (rand.NextDouble() * 2 - 1) *
                        mutationStrength;
                }
            }

            for (int i = 0; i < outputSize; i++)
            {
                for (int j = 0; j < hiddenSize; j++)
                {
                    if (rand.NextDouble() < mutationRate)
                    {
                        weightsHiddenOutput[i, j] +=
                            (rand.NextDouble() * 2 - 1) *
                            mutationStrength;
                    }
                }

                if (rand.NextDouble() < mutationRate)
                {
                    biasesOutput[i] +=
                        (rand.NextDouble() * 2 - 1) *
                        mutationStrength;
                }
            }
        }

        public static NeuralNetwork Crossover(
            NeuralNetwork parent1,
            NeuralNetwork parent2)
        {
            if (parent1.inputSize != parent2.inputSize ||
                parent1.hiddenSize != parent2.hiddenSize ||
                parent1.outputSize != parent2.outputSize)
            {
                throw new ArgumentException(
                    "Parent networks must have identical architectures.");
            }

            NeuralNetwork child = parent1.Clone();

            Random random = new Random();

            for (int i = 0; i < child.hiddenSize; i++)
            {
                for (int j = 0; j < child.inputSize; j++)
                {
                    if (random.NextDouble() < 0.5)
                    {
                        child.weightsInputHidden[i, j] =
                            parent2.weightsInputHidden[i, j];
                    }
                }

                if (random.NextDouble() < 0.5)
                    child.biasesHidden[i] = parent2.biasesHidden[i];
            }

            for (int i = 0; i < child.outputSize; i++)
            {
                for (int j = 0; j < child.hiddenSize; j++)
                {
                    if (random.NextDouble() < 0.5)
                    {
                        child.weightsHiddenOutput[i, j] =
                            parent2.weightsHiddenOutput[i, j];
                    }
                }

                if (random.NextDouble() < 0.5)
                    child.biasesOutput[i] = parent2.biasesOutput[i];
            }

            return child;
        }
    }
}
