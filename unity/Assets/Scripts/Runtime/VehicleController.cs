using UnityEngine;

namespace Lprs.Runtime
{
    /// Kinematic box vehicle driving towards -z. Position is a pure function of simulation time.
    public class VehicleController : MonoBehaviour
    {
        public int id, lane, framesRead0, framesRead1, framesRead2, framesRead3;
        public float enterTime, spawnZ, speed, length, width, height, plateHeight, laneX;

        public float FrontZ(float t) => spawnZ - speed * (t - enterTime);

        public void Apply(float t)
        {
            transform.position = new Vector3(laneX, height / 2f, FrontZ(t) + length / 2f);
        }
    }
}
