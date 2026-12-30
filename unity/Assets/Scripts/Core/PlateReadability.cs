using System;
using System.Collections.Generic;

namespace Lprs.Core
{
    /// Region-independent plate description (metres).
    [Serializable]
    public struct PlateSpec
    {
        public double width, height, charHeight;
        public PlateSpec(double width, double height, double charHeight)
        { this.width = width; this.height = height; this.charHeight = charHeight; }
    }

    [Serializable]
    public struct Criteria
    {
        public double hMinPx, thetaMaxDeg, visibleMin, blurMaxRatio;
        public static Criteria Default => new Criteria
        { hMinPx = 15, thetaMaxDeg = 35, visibleMin = 0.95, blurMaxRatio = 0.12 };
    }

    public struct FrameResult { public bool Readable; public double CharPx, ThetaDeg, BlurRatio, Visible; }

    public static class PlateReadability
    {
        private const int Nx = 7, Ny = 3;

        /// Predicates R1-R5 for one frame. plateCentre faces -z. occluders exclude the target vehicle.
        public static FrameResult Evaluate(PinholeCamera cam, Vec3 plateCentre, double speed,
                                           PlateSpec plate, Criteria crit, IReadOnlyList<Box> occluders)
        {
            var r = new FrameResult();
            var los = cam.Position - plateCentre;
            double cos = Vec3.Dot(los, new Vec3(0, 0, -1)) / los.Length;
            r.ThetaDeg = Math.Acos(Math.Max(-1, Math.Min(1, cos))) * 180.0 / Math.PI;

            bool inFrame = true;
            var samples = new Vec3[Nx * Ny];
            for (int j = 0; j < Ny; j++)
                for (int i = 0; i < Nx; i++)
                {
                    var p = plateCentre + new Vec3((i / (double)(Nx - 1) - 0.5) * plate.width,
                                                   (j / (double)(Ny - 1) - 0.5) * plate.height, 0);
                    samples[j * Nx + i] = p;
                    if (!cam.Project(p, out double u, out double v) ||
                        u < 0 || u >= cam.Width || v < 0 || v >= cam.Height) inFrame = false;
                }

            var half = new Vec3(0, plate.charHeight / 2.0, 0);
            if (cam.Project(plateCentre + half, out double u1, out double v1) &&
                cam.Project(plateCentre - half, out double u2, out double v2))
                r.CharPx = Math.Sqrt((u1 - u2) * (u1 - u2) + (v1 - v2) * (v1 - v2));

            double blurPx = double.PositiveInfinity;
            if (cam.Project(plateCentre, out double a, out double b) &&
                cam.Project(plateCentre - new Vec3(0, 0, speed * cam.ExposureS), out double c, out double d))
                blurPx = Math.Sqrt((a - c) * (a - c) + (b - d) * (b - d));
            r.BlurRatio = blurPx / Math.Max(r.CharPx, 1e-9);

            if (!inFrame || r.ThetaDeg >= 90) return r;

            // Visibility is reported for every in-frame plate, because a reader is attempted on marginal frames too.
            int blocked = 0;
            foreach (var s in samples)
                foreach (var box in occluders)
                    if (box.BlocksSegment(cam.Position, s)) { blocked++; break; }
            r.Visible = 1.0 - blocked / (double)samples.Length;
            r.Readable = r.CharPx >= crit.hMinPx && r.ThetaDeg <= crit.thetaMaxDeg
                         && blurPx <= crit.blurMaxRatio * r.CharPx && r.Visible >= crit.visibleMin;
            return r;
        }
    }
}
