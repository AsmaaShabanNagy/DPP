

import time

import numpy as np
from dask.distributed import Client, LocalCluster

from kmeans_engine import (initialize_centroids, partial_stats, update_centroids,
                           final_inertia, pack_result, generate_dataset,
                           kmeans_sequential, PeakMemory)


def make_chunks(n, chunk_size):
    return [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]


def kmeans_distributed(data, n_clusters, n_workers=2, chunk_size=10000, max_iter=100,
                       tolerance=1e-4, seed=42, scheduling="dynamic",
                       progress_callback=None, stop_event=None, client=None):
    
    t_setup = time.perf_counter()
    own_client = client is None
    cluster = None
    if own_client:
        cluster = LocalCluster(n_workers=n_workers, threads_per_worker=1,
                               processes=True, dashboard_address=None)
        client = Client(cluster)
    addrs = list(client.scheduler_info().get("workers", {}))
    n_workers = len(addrs) or n_workers

    ranges = make_chunks(len(data), chunk_size)
    chunk_futs = []
    for i, (s, e) in enumerate(ranges):
        if scheduling == "static":
            
            chunk_futs.append(client.scatter(data[s:e], workers=[addrs[i % len(addrs)]]))
        else:
            
            chunk_futs.append(client.scatter(data[s:e]))
    setup_time = time.perf_counter() - t_setup

    per_iter, walls = [], []
    try:
        t_start = time.perf_counter()
        centroids = initialize_centroids(data, n_clusters, seed)

        for _ in range(max_iter):
            if stop_event is not None and stop_event.is_set():
                break
            t0 = time.perf_counter()
            c_fut = client.scatter(centroids, broadcast=True)   
            if scheduling == "static":
                futs = [client.submit(partial_stats, cf, c_fut, pure=False,
                                      workers=[addrs[i % len(addrs)]], allow_other_workers=False)
                        for i, cf in enumerate(chunk_futs)]
            else:
                futs = [client.submit(partial_stats, cf, c_fut, pure=False, retries=2)
                        for cf in chunk_futs]
            results = client.gather(futs)
            walls.append(time.perf_counter() - t0)
            per_iter.append(results)
            client.cancel([c_fut])

            total_sums = sum(r[0] for r in results)
            total_counts = sum(r[1] for r in results)
            new_centroids = update_centroids(centroids, total_sums, total_counts)
            movement = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

            if progress_callback:
                progress_callback(len(per_iter), max_iter)
            if movement < tolerance:
                break

        labels, inertia = final_inertia(data, centroids)
        compute_time = time.perf_counter() - t_start
    finally:
        client.cancel(chunk_futs)
        if own_client:
            client.close()
            cluster.close()

    return pack_result(labels, centroids, inertia, per_iter, walls,
                       n_workers, compute_time, setup_time)


def run_distributed(params):
    
    data = params.get("data")
    if data is None:
        data, _ = generate_dataset(params.get("dataset_size", 10000), params.get("n_features", 2),
                                   params["n_clusters"], params.get("seed", 42))
    with PeakMemory() as mem:
        out = kmeans_distributed(
            data, params["n_clusters"], n_workers=params.get("n_workers", 2),
            chunk_size=params.get("chunk_size", 10000), max_iter=params.get("max_iter", 100),
            seed=params.get("seed", 42), scheduling=params.get("scheduling", "dynamic"),
            progress_callback=params.get("progress_callback"),
            stop_event=params.get("stop_event"), client=params.get("client"))
    res = {k: out[k] for k in ("centroids", "inertia", "iterations")}
    if params.get("keep_labels"):
        res["labels"] = out["labels"]
    return {
        "output": res, "total_time": out["compute_time"], "task_times": out["task_times"],
        "worker_stats": out["worker_stats"], "task_records": out["task_records"],
        "completed": out["completed"], "failed": out["failed"],
        "memory_mb": mem.peak, "comm_overhead": out["comm_overhead"],
        "startup_time": out["setup_time"],
    }


if __name__ == "__main__":     
    cases = [  
        (10_000, 3, 2, 10_000, "dynamic"),   
        (10_001, 4, 2, 3_000, "dynamic"),    
        (10_000, 4, 1, 1_000, "static"),    
        (10_000, 4, 4, 5_000, "dynamic"),    
        (100_000, 5, 4, 10_000, "static"),
        (100_000, 5, 4, 10_000, "dynamic"),
    ]
    all_ok = []
    for n, k, w, cs, sch in cases:
        data, _ = generate_dataset(n, 2, k, 42)
        seq = kmeans_sequential(data, k, seed=42)
        dist = kmeans_distributed(data, k, n_workers=w, chunk_size=cs, scheduling=sch)
        ok = (np.allclose(seq["centroids"], dist["centroids"], atol=1e-8)
              and seq["iterations"] == dist["iterations"])
        all_ok.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} | n={n} K={k} w={w} chunk={cs} {sch:7s} | "
              f"iters seq/dist={seq['iterations']}/{dist['iterations']} | "
              f"t seq={seq['compute_time']:.3f}s dist={dist['compute_time']:.3f}s "
              f"setup={dist['setup_time']:.2f}s")
    print("ALL PASSED" if all(all_ok) else "SOME FAILED")
