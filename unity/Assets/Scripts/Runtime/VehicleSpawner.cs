using System.Collections.Generic;
using UnityEngine;

namespace Lprs.Runtime
{
    /// Creates a seeded, repeatable traffic stream with shifted-exponential headways.
    public class VehicleSpawner : MonoBehaviour
    {
        public int lanes = 3;
        public float laneWidth = 3.5f;
        public float flowVehPerHour = 1000f;
        public float speedKmh = 60f;
        [Range(0f, 0.8f)] public float heavyShare = 0.10f;
        public int vehiclesPerLane = 30;
        public float minGap = 2f;
        public float spawnZ = 60f;

        // length, width, height, plate height : car, van, bus, truck
        private static readonly float[,] Classes =
        { {4.5f, 1.8f, 1.5f, 0.50f}, {5.5f, 2.0f, 2.4f, 0.65f}, {12f, 2.55f, 3.2f, 0.70f}, {16.5f, 2.55f, 4.0f, 0.90f} };

        public List<VehicleController> Spawn(int seed)
        {
            var rng = new System.Random(seed);
            var list = new List<VehicleController>();
            float v = speedKmh / 3.6f, meanH = 3600f / flowVehPerHour;
            for (int lane = 0; lane < lanes; lane++)
            {
                float t = (float)rng.NextDouble() * meanH, prevLen = 0f;
                for (int i = 0; i < vehiclesPerLane; i++)
                {
                    double u = rng.NextDouble();
                    int c = u < 0.9 - heavyShare ? 0 : u < 1.0 - heavyShare ? 1 : u < 1.0 - heavyShare / 2 ? 2 : 3;
                    float hMin = (prevLen + minGap) / v;
                    t += hMin - Mathf.Max(meanH - hMin, 0.05f) * Mathf.Log(1f - (float)rng.NextDouble());

                    var go = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    var vc = go.AddComponent<VehicleController>();
                    vc.id = list.Count; vc.lane = lane; vc.enterTime = t; vc.spawnZ = spawnZ; vc.speed = v;
                    vc.length = Classes[c, 0]; vc.width = Classes[c, 1]; vc.height = Classes[c, 2];
                    vc.plateHeight = Classes[c, 3];
                    vc.laneX = (lane - (lanes - 1) / 2f) * laneWidth;
                    go.transform.localScale = new Vector3(vc.width, vc.height, vc.length);
                    vc.Apply(0f);
                    list.Add(vc);
                    prevLen = vc.length;
                }
            }
            return list;
        }
    }
}
