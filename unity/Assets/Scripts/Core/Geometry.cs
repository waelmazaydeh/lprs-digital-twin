// Engine-independent core (no UnityEngine dependency) so it can be unit-tested with plain .NET.
using System;

namespace Lprs.Core
{
    public readonly struct Vec3
    {
        public readonly double X, Y, Z;
        public Vec3(double x, double y, double z) { X = x; Y = y; Z = z; }
        public static Vec3 operator +(Vec3 a, Vec3 b) => new Vec3(a.X + b.X, a.Y + b.Y, a.Z + b.Z);
        public static Vec3 operator -(Vec3 a, Vec3 b) => new Vec3(a.X - b.X, a.Y - b.Y, a.Z - b.Z);
        public static Vec3 operator *(Vec3 a, double s) => new Vec3(a.X * s, a.Y * s, a.Z * s);
        public static double Dot(Vec3 a, Vec3 b) => a.X * b.X + a.Y * b.Y + a.Z * b.Z;
        public static Vec3 Cross(Vec3 a, Vec3 b) =>
            new Vec3(a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X);
        public double Length => Math.Sqrt(Dot(this, this));
        public Vec3 Normalized => this * (1.0 / Length);
    }

    public readonly struct Box
    {
        public readonly Vec3 Min, Max;
        public Box(Vec3 min, Vec3 max) { Min = min; Max = max; }

        /// Slab test for the segment origin -> target.
        public bool BlocksSegment(Vec3 origin, Vec3 target)
        {
            var d = target - origin;
            double tn = double.NegativeInfinity, tf = double.PositiveInfinity;
            Slab(origin.X, d.X, Min.X, Max.X, ref tn, ref tf);
            Slab(origin.Y, d.Y, Min.Y, Max.Y, ref tn, ref tf);
            Slab(origin.Z, d.Z, Min.Z, Max.Z, ref tn, ref tf);
            return tf >= Math.Max(tn, 0.0) && tn < 1.0 - 1e-4;
        }

        private static void Slab(double o, double d, double lo, double hi, ref double tn, ref double tf)
        {
            if (Math.Abs(d) < 1e-12) d = 1e-12;
            double t1 = (lo - o) / d, t2 = (hi - o) / d;
            tn = Math.Max(tn, Math.Min(t1, t2));
            tf = Math.Min(tf, Math.Max(t1, t2));
        }
    }

    /// Ideal pinhole camera. Road frame: x lateral, y up, z distance upstream of the camera line.
    public sealed class PinholeCamera
    {
        public readonly Vec3 Position, Forward, Right, Up;
        public readonly double HfovDeg, ExposureS;
        public readonly int Width, Height;

        public PinholeCamera(Vec3 position, Vec3 forward, double hfovDeg,
                             int width = 1920, int height = 1080, double exposureS = 1.0 / 2000.0)
        {
            Position = position; Forward = forward.Normalized;
            Right = Vec3.Cross(Forward, new Vec3(0, 1, 0)).Normalized;
            Up = Vec3.Cross(Right, Forward);
            HfovDeg = hfovDeg; Width = width; Height = height; ExposureS = exposureS;
        }

        public double FocalPx => Width / (2.0 * Math.Tan(HfovDeg * Math.PI / 360.0));

        public bool Project(Vec3 p, out double u, out double v)
        {
            var d = p - Position;
            double depth = Vec3.Dot(d, Forward);
            u = v = 0;
            if (depth <= 1e-6) return false;
            u = Width / 2.0 + FocalPx * Vec3.Dot(d, Right) / depth;
            v = Height / 2.0 - FocalPx * Vec3.Dot(d, Up) / depth;
            return true;
        }
    }
}
