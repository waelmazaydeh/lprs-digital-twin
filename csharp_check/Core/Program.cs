// Reads cases exported by python/tests/crosscheck.py and prints the C# core's answers.
using System.Globalization;
using Lprs.Core;

var ci = CultureInfo.InvariantCulture;
var lines = File.ReadAllLines(args[0]);
var cams = new Dictionary<string, List<List<PlateRead>>>();
foreach (var line in lines)
{
    var f = line.Split(',');
    if (f[0] == "G")
    {
        double[] v = f.Skip(1).Select(s => double.Parse(s, ci)).ToArray();
        var cam = new PinholeCamera(new Vec3(v[0], v[1], v[2]), new Vec3(v[3], v[4], v[5]), v[6]);
        var boxes = new List<Box>();
        for (int i = 14; i + 5 < v.Length; i += 6)
            boxes.Add(new Box(new Vec3(v[i], v[i + 1], v[i + 2]), new Vec3(v[i + 3], v[i + 4], v[i + 5])));
        var r = PlateReadability.Evaluate(cam, new Vec3(v[7], v[8], v[9]), v[10],
                                          new PlateSpec(v[11], v[12], v[13]), Criteria.Default, boxes);
        Console.WriteLine($"G,{(r.Readable ? 1 : 0)},{r.CharPx.ToString("R", ci)},{r.ThetaDeg.ToString("R", ci)},{r.Visible.ToString("R", ci)}");
    }
    else if (f[0] == "R")   // R,case,camera,text,weight,conf...
    {
        if (!cams.ContainsKey(f[1])) cams[f[1]] = new() { new(), new() };
        cams[f[1]][int.Parse(f[2])].Add(new PlateRead(f[3],
            f.Skip(5).Select(s => double.Parse(s, ci)).ToArray(), double.Parse(f[4], ci)));
    }
}
foreach (var kv in cams)
{
    var d = new[] { Fusion.BestFrame(kv.Value), Fusion.Agreement(kv.Value), Fusion.Majority(kv.Value),
                    Fusion.WeightedVote(kv.Value.SelectMany(c => c)), Fusion.DempsterShafer(kv.Value), Fusion.Cef(kv.Value) };
    Console.WriteLine("F," + kv.Key + "," + string.Join(",", d.Select(x => (x.Text ?? "-") + ":" + x.Score.ToString("R", ci))));
}
