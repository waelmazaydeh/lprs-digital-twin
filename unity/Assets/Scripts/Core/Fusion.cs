using System;
using System.Collections.Generic;
using System.Linq;

namespace Lprs.Core
{
    /// One OCR output for one frame: plate text, per-character confidence, geometric quality weight.
    public sealed class PlateRead
    {
        public readonly string Text; public readonly double[] Conf; public readonly double Weight;
        public PlateRead(string text, double[] conf, double weight) { Text = text; Conf = conf; Weight = weight; }
        public double Score => Math.Exp(Conf.Average(c => Math.Log(Math.Max(1e-6, Math.Min(1.0, c)))));
    }

    public readonly struct Decision
    {
        public readonly string Text; public readonly double Score;
        public Decision(string text, double score) { Text = text; Score = score; }
    }

    /// Track-level fusion. Input: one list of reads per camera.
    public static class Fusion
    {
        public const string Alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        private static readonly Decision None = new Decision(null, 0);

        public static Decision BestFrame(IList<List<PlateRead>> cams)
        {
            var all = cams.SelectMany(c => c).ToList();
            if (all.Count == 0) return None;
            var best = all.OrderByDescending(r => r.Score).First();
            return new Decision(best.Text, best.Score);
        }

        public static Decision WeightedVote(IEnumerable<PlateRead> reads)
        {
            var list = reads.ToList();
            if (list.Count == 0) return None;
            var groups = list.GroupBy(r => r.Text).ToList();
            var best = groups.OrderByDescending(g => g.Sum(r => r.Score)).First();
            double share = best.Sum(r => r.Score) / list.Sum(r => r.Score);
            return new Decision(best.Key, share * best.Average(r => r.Score));
        }

        public static Decision Agreement(IList<List<PlateRead>> cams)
        {
            var a = cams.Where(c => c.Count > 0).Select(c => WeightedVote(c))
                        .OrderByDescending(d => d.Score).ToList();
            for (int i = 0; i < a.Count; i++)
                for (int j = i + 1; j < a.Count; j++)
                    if (a[i].Text == a[j].Text) return new Decision(a[i].Text, Math.Min(a[i].Score, a[j].Score));
            return None;
        }

        public static Decision Majority(IList<List<PlateRead>> cams)
        {
            var all = cams.SelectMany(c => c).ToList();
            if (all.Count == 0) return None;
            var best = all.GroupBy(r => r.Text).OrderByDescending(g => g.Count()).First();
            return new Decision(best.Key, best.Count() / (double)all.Count);
        }

        public static Decision DempsterShafer(IList<List<PlateRead>> cams, double reliability = 0.9)
        {
            var bel = new Dictionary<string, double>();
            var order = new List<string>();
            double theta = 1.0;
            foreach (var cam in cams)
            {
                if (cam.Count == 0) continue;
                var d = WeightedVote(cam);
                double m = reliability * Math.Min(d.Score, 0.999);
                var next = new Dictionary<string, double>();
                foreach (var h in order) next[h] = bel[h] * ((1 - m) + (h == d.Text ? m : 0));
                if (!next.ContainsKey(d.Text)) { next[d.Text] = 0; order.Add(d.Text); }
                next[d.Text] += theta * m;
                theta *= 1 - m;
                double z = next.Values.Sum() + theta;   // 1 - conflict
                bel = order.ToDictionary(h => h, h => next[h] / z);
                theta /= z;
            }
            if (bel.Count == 0) return None;
            var best = order.OrderByDescending(h => bel[h]).First();
            return new Decision(best, bel[best]);
        }

        /// Character Evidence Fusion, CEF (Algorithm 1 of the paper). Geometry weighting is an ablation.
        public static Decision Cef(IList<List<PlateRead>> cams, double gamma = 0.5, bool geometryWeighted = false)
        {
            var all = cams.SelectMany(c => c).ToList();
            if (all.Count == 0) return None;
            int len = all[0].Text.Length, A = Alphabet.Length;
            double wMax = Math.Max(all.Max(r => r.Weight), 1e-9);
            var score = new double[len, A];
            foreach (var r in all)
            {
                double w = (geometryWeighted ? r.Weight / wMax : 1.0) / Math.Pow(all.Count, gamma);
                for (int k = 0; k < len; k++)
                {
                    double p = Math.Max(1.0 / A, Math.Min(0.995, r.Conf[k]));
                    int seen = Alphabet.IndexOf(r.Text[k]);
                    for (int s = 0; s < A; s++)
                        score[k, s] += w * Math.Log(s == seen ? p : (1 - p) / (A - 1));
                }
            }
            var chars = new char[len];
            double nlp = 0.0;                    // -ln of the product of winning posteriors
            for (int k = 0; k < len; k++)
            {
                int best = 0;
                for (int s = 1; s < A; s++) if (score[k, s] > score[k, best]) best = s;
                double rest = 0;
                for (int s = 0; s < A; s++) if (s != best) rest += Math.Exp(score[k, s] - score[k, best]);
                chars[k] = Alphabet[best];
                nlp += Log1p(rest);
            }
            // score -ln(1 - P): same order as P, but it does not round to one when many confident frames agree
            double miss = nlp < 1e-5 ? nlp * (1 - nlp / 2 + nlp * nlp / 6) : 1 - Math.Exp(-nlp);
            return new Decision(new string(chars), -Math.Log(Math.Max(miss, 1e-300)));
        }

        private static double Log1p(double x) => x < 1e-5 ? x * (1 - x / 2 + x * x / 3) : Math.Log(1 + x);
    }
}
