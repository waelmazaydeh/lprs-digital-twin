// Minimal stand-ins so the Runtime scripts can be type-checked without Unity. Not used inside Unity.
namespace UnityEngine
{
    public class Object { public static void Destroy(Object o) { } }
    public class Component : Object { public Transform transform => null; public GameObject gameObject => null; public T GetComponent<T>() => default; }
    public class MonoBehaviour : Component { }
    public class Transform : Component { public Vector3 position, localScale; }
    public class GameObject : Object
    {
        public Transform transform => null;
        public static GameObject CreatePrimitive(PrimitiveType t) => new GameObject();
        public T AddComponent<T>() where T : new() => new T();
    }
    public enum PrimitiveType { Cube }
    public struct Vector3 { public float x, y, z; public Vector3(float a, float b, float c) { x = a; y = b; z = c; } }
    public static class Mathf
    {
        public static float Max(float a, float b) => System.Math.Max(a, b);
        public static float Log(float a) => (float)System.Math.Log(a);
        public static int CeilToInt(float a) => (int)System.Math.Ceiling(a);
    }
    public static class Debug { public static void Log(object o) { } }
    public static class Application { public static string persistentDataPath => "."; }
    public class RangeAttribute : System.Attribute { public RangeAttribute(float a, float b) { } }
    public class RequireComponent : System.Attribute { public RequireComponent(System.Type t) { } }
}
