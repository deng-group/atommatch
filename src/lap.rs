//! Dense linear assignment (shortest augmenting path Hungarian, O(n^3)).

/// Solve min-cost perfect assignment for a square `n x n` row-major cost matrix.
/// Returns `assign[row] = col`.
pub fn solve(cost: &[f64], n: usize) -> Vec<usize> {
    let mut h = Hungarian::new(cost, n);
    for i in 1..=n {
        h.add_row(i);
    }
    h.assignment()
}

/// State of the e-maxx formulation: 1-indexed rows and columns, column 0 is a sentinel.
struct Hungarian<'a> {
    cost: &'a [f64],
    n: usize,
    /// Row and column potentials.
    u: Vec<f64>,
    v: Vec<f64>,
    /// `p[col]`: row matched to `col` (0: none).
    p: Vec<usize>,
    /// `way[col]`: previous column on the shortest augmenting path.
    way: Vec<usize>,
    minv: Vec<f64>,
    used: Vec<bool>,
}

impl<'a> Hungarian<'a> {
    fn new(cost: &'a [f64], n: usize) -> Self {
        let m = n + 1;
        Self { cost, n, u: vec![0.0; m], v: vec![0.0; m], p: vec![0; m], way: vec![0; m], minv: vec![0.0; m], used: vec![false; m] }
    }

    /// Match row `i` by growing a shortest augmenting path, then flipping it.
    fn add_row(&mut self, i: usize) {
        self.p[0] = i;
        self.minv.fill(f64::INFINITY);
        self.used.fill(false);
        let mut j0 = 0;
        loop {
            j0 = self.grow(j0);
            if self.p[j0] == 0 {
                break;
            }
        }
        while j0 != 0 {
            let j1 = self.way[j0];
            self.p[j0] = self.p[j1];
            j0 = j1;
        }
    }

    /// Add column `j0` to the tree, update potentials; returns the next column to add.
    fn grow(&mut self, j0: usize) -> usize {
        self.used[j0] = true;
        let (delta, j1) = self.relax(j0);
        for j in 0..=self.n {
            if self.used[j] {
                self.u[self.p[j]] += delta;
                self.v[j] -= delta;
            } else {
                self.minv[j] -= delta;
            }
        }
        j1
    }

    /// Relax reduced costs from the row matched to `j0`; returns the smallest slack and its column.
    fn relax(&mut self, j0: usize) -> (f64, usize) {
        let (n, i0) = (self.n, self.p[j0]);
        let row = &self.cost[(i0 - 1) * n..i0 * n];
        let (mut delta, mut j1) = (f64::INFINITY, 0);
        for j in 1..=n {
            if self.used[j] {
                continue;
            }
            let cur = row[j - 1] - self.u[i0] - self.v[j];
            if cur < self.minv[j] {
                self.minv[j] = cur;
                self.way[j] = j0;
            }
            if self.minv[j] < delta {
                delta = self.minv[j];
                j1 = j;
            }
        }
        (delta, j1)
    }

    fn assignment(&self) -> Vec<usize> {
        let mut assign = vec![0; self.n];
        for (j, &i) in self.p.iter().enumerate().skip(1) {
            if i > 0 {
                assign[i - 1] = j - 1;
            }
        }
        assign
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(cost: &[f64], n: usize) -> f64 {
        fn rec(cost: &[f64], n: usize, r: usize, used: &mut Vec<bool>) -> f64 {
            if r == n {
                return 0.0;
            }
            let mut best = f64::INFINITY;
            for c in 0..n {
                if !used[c] {
                    used[c] = true;
                    best = best.min(cost[r * n + c] + rec(cost, n, r + 1, used));
                    used[c] = false;
                }
            }
            best
        }
        rec(cost, n, 0, &mut vec![false; n])
    }

    #[test]
    fn matches_bruteforce() {
        let mut seed = 12345u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % 1000) as f64 / 10.0
        };
        for n in 1..=7 {
            for _ in 0..20 {
                let cost: Vec<f64> = (0..n * n).map(|_| rnd()).collect();
                let a = solve(&cost, n);
                let s: f64 = a.iter().enumerate().map(|(r, &c)| cost[r * n + c]).sum();
                assert!((s - brute(&cost, n)).abs() < 1e-9);
            }
        }
    }
}
