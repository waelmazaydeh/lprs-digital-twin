using System.Collections.Generic;
using System.IO;
using System.Text;
using UnityEngine;
using Lprs.Core;

namespace Lprs.Runtime
{
    [System.Serializable]
    public class CameraSetup
    {
        public string name = "cam";
        public Vector3 position = new Vector3(6.25f, 6f, 0f);
        public Vector3 forward = new Vector3(-0.25f, -0.25f, 0.93f);
        public float hfovDeg = 26.75f;
    }

    /// Attach to an empty GameObject in an empty scene and press Play.
    /// Time is advanced by a fixed 1/fps per rendered frame, so results do not depend on frame rate.
    [RequireComponent(typeof(VehicleSpawner))]
    public class SimulationManager : MonoBehaviour
    {
        public CameraSetup[] cameras = { new CameraSetup() };   // at most 4
        public PlateSpec plate = new PlateSpec(0.52, 0.11, 0.077);
        public Criteria criteria = Criteria.Default;
        public int trials = 5, minFrames = 3, seed = 0;
        public float fps = 30f, zFar = 45f, zNear = 3f;
        public int stepsPerUpdate = 10;
        public string resultsFileName = "passages.csv";

        private VehicleSpawner spawner;
        private List<VehicleController> vehicles;
        private readonly StringBuilder log = new StringBuilder("trial,vehicle,lane,camera,frames_readable,read\n");
        private int trial, frame, lastFrame;

        private void Start() { spawner = GetComponent<VehicleSpawner>(); Begin(); }

        private void Begin()
        {
            vehicles = spawner.Spawn(seed + trial);
            frame = 0;
            float end = 0f;
            foreach (var v in vehicles) end = Mathf.Max(end, v.enterTime + (v.spawnZ - zNear) / v.speed);
            lastFrame = Mathf.CeilToInt(end * fps);
        }

        private static Vec3 V(Vector3 a) => new Vec3(a.x, a.y, a.z);

        private void Update()
        {
            for (int s = 0; s < stepsPerUpdate && trial < trials; s++) Step();
        }

        private void Step()
        {
            float t = frame / fps;
            foreach (var v in vehicles) v.Apply(t);
            var rigs = new PinholeCamera[cameras.Length];
            for (int c = 0; c < cameras.Length; c++)
                rigs[c] = new PinholeCamera(V(cameras[c].position), V(cameras[c].forward), cameras[c].hfovDeg);

            var boxes = new List<Box>();
            foreach (var target in vehicles)
            {
                float z = target.FrontZ(t);
                if (z > zFar || z < zNear) continue;
                boxes.Clear();
                foreach (var o in vehicles)
                {
                    if (o == target || o.FrontZ(t) >= z) continue;   // only vehicles nearer the cameras
                    float oz = o.FrontZ(t);
                    boxes.Add(new Box(new Vec3(o.laneX - o.width / 2, 0, oz),
                                      new Vec3(o.laneX + o.width / 2, o.height, oz + o.length)));
                }
                var centre = new Vec3(target.laneX, target.plateHeight, z);
                for (int c = 0; c < rigs.Length; c++)
                {
                    if (!PlateReadability.Evaluate(rigs[c], centre, target.speed, plate, criteria, boxes).Readable)
                        continue;
                    if (c == 0) target.framesRead0++;
                    else if (c == 1) target.framesRead1++;
                    else if (c == 2) target.framesRead2++;
                    else if (c == 3) target.framesRead3++;
                }
            }
            if (++frame > lastFrame) Finish();
        }

        private void Finish()
        {
            foreach (var v in vehicles)
            {
                int[] n = { v.framesRead0, v.framesRead1, v.framesRead2, v.framesRead3 };
                for (int c = 0; c < cameras.Length && c < 4; c++)
                    log.AppendLine($"{trial},{v.id},{v.lane + 1},{cameras[c].name},{n[c]},{(n[c] >= minFrames ? 1 : 0)}");
                Destroy(v.gameObject);
            }
            if (++trial < trials) { Begin(); return; }
            var path = Path.Combine(Application.persistentDataPath, resultsFileName);
            File.WriteAllText(path, log.ToString());
            Debug.Log("Campaign finished: " + path);
        }
    }
}
