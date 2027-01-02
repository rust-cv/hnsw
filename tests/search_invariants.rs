use hnsw::{Hnsw, Params, Searcher};
use rand::Rng;
use rand_core::SeedableRng;
use rand_pcg::Pcg64;
use space::{Knn, Metric, Neighbor};

#[derive(Clone, Copy, Default)]
struct U8Hamming;

impl Metric<u8> for U8Hamming {
    type Unit = u8;

    fn distance(&self, &a: &u8, &b: &u8) -> u8 {
        (a ^ b).count_ones() as u8
    }
}

#[test]
fn multi_layer_exact_tie_ordering_and_searcher_reuse() {
    // M = 4, M0 = 8 with 256 points builds >= 3 layers, exercising Layer::NonZero
    // (cap == 1 and cap > 1 during insert), Layer::Zero, fast-reject, and exact
    // insertion-order tie breaking on small discrete distances (0..=8).
    let mut rng = Pcg64::from_seed([9; 32]);
    let data: Vec<u8> = (0..256).map(|_| rng.gen::<u8>()).collect();

    let mut hnsw: Hnsw<U8Hamming, u8, Pcg64, 4, 8> =
        Hnsw::new_params(U8Hamming, Params::new().ef_construction(32));
    let mut reused = Searcher::default();
    for &x in &data {
        hnsw.insert(x, &mut reused);
    }
    assert!(
        hnsw.layers() >= 3,
        "expected multi-layer graph, got {} layers",
        hnsw.layers()
    );

    // Every query with a reused Searcher must match a fresh Searcher element-for-element
    // across ef = 1, 4, 16, 64, search_layer(level = 1), and Knn::knn.
    for q in [0u8, 0x55, 0xAA, 0xFF, 0x0F, 0xF0] {
        for &ef in &[1usize, 4, 16, 64] {
            let k = core::cmp::min(ef, 8);
            let mut out_reused = vec![
                Neighbor {
                    index: !0,
                    distance: !0u8,
                };
                k
            ];
            let mut out_fresh = out_reused.clone();
            let mut fresh = Searcher::default();

            let r1 = hnsw.nearest(&q, ef, &mut reused, &mut out_reused);
            let r2 = hnsw.nearest(&q, ef, &mut fresh, &mut out_fresh);
            assert_eq!(r1, r2, "reused vs fresh mismatch for q={:#x}, ef={}", q, ef);
            assert!(
                r1.windows(2).all(|w| w[0].distance <= w[1].distance),
                "nearest output not sorted for q={:#x}, ef={}",
                q,
                ef
            );
            for n in r1.iter() {
                assert_eq!(n.distance, U8Hamming.distance(&q, &data[n.index]));
            }
        }

        let mut l1_reused = [Neighbor {
            index: !0,
            distance: !0u8,
        }; 1];
        let mut l1_fresh = l1_reused;
        let mut fresh = Searcher::default();
        assert_eq!(
            hnsw.search_layer(&q, 16, 1, &mut reused, &mut l1_reused),
            hnsw.search_layer(&q, 16, 1, &mut fresh, &mut l1_fresh)
        );

        let knn_out = hnsw.knn(&q, 6);
        let mut manual = [Neighbor {
            index: !0,
            distance: !0u8,
        }; 6];
        let manual_out = hnsw.nearest(&q, 22, &mut reused, &mut manual);
        assert_eq!(knn_out.as_slice(), manual_out);
    }

    // Reusing the same Searcher across a smaller graph must clear and resize cleanly.
    let mut small: Hnsw<U8Hamming, u8, Pcg64, 4, 8> =
        Hnsw::new_params(U8Hamming, Params::new().ef_construction(16));
    for &x in &data[..16] {
        small.insert(x, &mut reused);
    }
    let mut out_small_reused = [Neighbor {
        index: !0,
        distance: !0u8,
    }; 4];
    let mut out_small_fresh = out_small_reused;
    let mut fresh = Searcher::default();
    assert_eq!(
        small.nearest(&0x55, 8, &mut reused, &mut out_small_reused),
        small.nearest(&0x55, 8, &mut fresh, &mut out_small_fresh)
    );

    // Pin exact outputs (including tie-breaking order) for deterministic queries.
    let mut exact_ef1 = [Neighbor {
        index: !0,
        distance: !0u8,
    }; 1];
    hnsw.nearest(&0x55, 1, &mut reused, &mut exact_ef1);
    assert_eq!(
        exact_ef1,
        [Neighbor {
            index: 24,
            distance: 0
        }]
    );

    let mut exact_ef16 = [Neighbor {
        index: !0,
        distance: !0u8,
    }; 8];
    hnsw.nearest(&0x55, 16, &mut reused, &mut exact_ef16);
    assert_eq!(
        exact_ef16,
        [
            Neighbor {
                index: 24,
                distance: 0
            },
            Neighbor {
                index: 199,
                distance: 0
            },
            Neighbor {
                index: 12,
                distance: 1
            },
            Neighbor {
                index: 75,
                distance: 1
            },
            Neighbor {
                index: 89,
                distance: 1
            },
            Neighbor {
                index: 119,
                distance: 1
            },
            Neighbor {
                index: 121,
                distance: 1
            },
            Neighbor {
                index: 160,
                distance: 1
            },
        ]
    );

    let mut exact_l1 = [Neighbor {
        index: !0,
        distance: !0u8,
    }; 1];
    hnsw.search_layer(&0x55, 16, 1, &mut reused, &mut exact_l1);
    assert_eq!(
        exact_l1,
        [Neighbor {
            index: 8,
            distance: 0
        }]
    );
}
