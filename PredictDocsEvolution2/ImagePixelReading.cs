
using System;
using System.Collections.Generic;
using System.Drawing;

namespace PredictDocEvolution2
{
    internal static class ImagePixelReading
    {
        public static Bitmap ConvertToBlackAndWhite(Bitmap original)
        {
            Bitmap result = new Bitmap(
                original.Width,
                original.Height);

            for (int x = 0; x < original.Width; x++)
            {
                for (int y = 0; y < original.Height; y++)
                {
                    Color pixel = original.GetPixel(x, y);

                    int gray = (int)(
                        0.299 * pixel.R +
                        0.587 * pixel.G +
                        0.114 * pixel.B);

                    gray = Math.Max(0, Math.Min(255, gray));

                    result.SetPixel(
                        x,
                        y,
                        Color.FromArgb(gray, gray, gray));
                }
            }

            return result;
        }

        public static void ConvertBitmapToPixels(
            Bitmap bitmap,
            out List<double> red,
            out List<double> blue,
            out List<double> green)
        {
            ConvertBitmapToPixels(
                bitmap,
                35,
                35,
                out red,
                out blue,
                out green);
        }

        public static void ConvertBitmapToPixels(
            Bitmap bitmap,
            int targetWidth,
            int targetHeight,
            out List<double> red,
            out List<double> blue,
            out List<double> green)
        {
            if (bitmap == null)
                throw new ArgumentNullException(nameof(bitmap));

            if (targetWidth <= 0 || targetHeight <= 0)
                throw new ArgumentException("Invalid image dimensions.");

            red = new List<double>(
                targetWidth * targetHeight);

            green = new List<double>(
                targetWidth * targetHeight);

            blue = new List<double>(
                targetWidth * targetHeight);

            // Nearest-neighbor resizing

            for (int y = 0; y < targetHeight; y++)
            {
                for (int x = 0; x < targetWidth; x++)
                {
                    int sourceX = Math.Min(
                        bitmap.Width - 1,
                        x * bitmap.Width / targetWidth);

                    int sourceY = Math.Min(
                        bitmap.Height - 1,
                        y * bitmap.Height / targetHeight);

                    Color pixel = bitmap.GetPixel(
                        sourceX,
                        sourceY);

                    // Convert to grayscale

                    double grayscale = (
                        0.299 * pixel.R +
                        0.587 * pixel.G +
                        0.114 * pixel.B
                    ) / 255.0;

                    red.Add(grayscale);
                    green.Add(grayscale);
                    blue.Add(grayscale);
                }
            }
        }

        public static double[] ConvertToInput(Bitmap bitmap)
        {
            List<double> red;
            List<double> green;
            List<double> blue;

            ConvertBitmapToPixels(
                bitmap,
                35,
                35,
                out red,
                out green,
                out blue);

            return red.ToArray();
        }
    }
}
