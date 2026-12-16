// CharoFaceUnlock - Rust based Face Unlock for Linux
// Copyright (C) 2026 Kana Wesley Yamada
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::math::l2_normalize;

/// Expected dimensionality of MobileFaceNet / ArcFace (`w600k_mbf`) identity embeddings.
pub const EMBEDDING_DIM: usize = 512;

/// An L2-normalized facial identity embedding vector.
///
/// Invariant: `values` is non-empty and always unit-length (`||v||_2 == 1.0`), enforced
/// at construction via [`Embedding::from_raw`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Embedding {
    values: Vec<f32>,
}

impl Embedding {
    /// Normalizes a raw feature vector into a unit-length [`Embedding`].
    pub fn from_raw(raw: &[f32]) -> Result<Self, CoreError> {
        let values = l2_normalize(raw)?;
        Ok(Self { values })
    }

    /// Returns the embedding dimensionality (typically `512`).
    #[inline]
    pub fn dim(&self) -> usize {
        self.values.len()
    }

    /// Returns the underlying unit-normalized vector slice.
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    /// Computes cosine similarity in `[-1.0, 1.0]` against another unit-normalized embedding.
    pub fn similarity(&self, other: &Self) -> Result<f32, CoreError> {
        if self.values.len() != other.values.len() {
            return Err(CoreError::DimensionMismatch {
                left: self.values.len(),
                right: other.values.len(),
            });
        }
        let dot: f64 = self
            .values
            .iter()
            .zip(other.values.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        Ok(dot.clamp(-1.0, 1.0) as f32)
    }

    /// Returns `true` if the cosine similarity with `other` meets or exceeds `threshold`.
    pub fn matches(&self, other: &Self, threshold: f32) -> Result<bool, CoreError> {
        Ok(self.similarity(other)? >= threshold)
    }

    /// Computes the maximum cosine similarity against a collection of enrolled embeddings.
    /// Returns `Ok(None)` when `enrolled` is empty.
    pub fn best_match_score<'a>(
        &self,
        enrolled: impl IntoIterator<Item = &'a Self>,
    ) -> Result<Option<f32>, CoreError> {
        let mut best: Option<f32> = None;
        for reference in enrolled {
            let sim = self.similarity(reference)?;
            best = Some(match best {
                Some(prev) => prev.max(sim),
                None => sim,
            });
        }
        Ok(best)
    }

    /// Returns `true` if any enrolled embedding matches this embedding at or above `threshold`.
    pub fn matches_any<'a>(
        &self,
        enrolled: impl IntoIterator<Item = &'a Self>,
        threshold: f32,
    ) -> Result<bool, CoreError> {
        Ok(self
            .best_match_score(enrolled)?
            .is_some_and(|score| score >= threshold))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_raw_normalizes_to_unit_length() {
        let emb = Embedding::from_raw(&[3.0, 4.0]).unwrap();
        assert_eq!(emb.dim(), 2);
        assert!((emb.as_slice()[0] - 0.6).abs() < 1e-6);
        assert!((emb.as_slice()[1] - 0.8).abs() < 1e-6);
        assert!((emb.similarity(&emb).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn from_raw_rejects_zero_vector() {
        assert_eq!(
            Embedding::from_raw(&[0.0, 0.0, 0.0]),
            Err(CoreError::ZeroNormVector)
        );
    }

    #[test]
    fn best_match_and_threshold_matching() {
        let live = Embedding::from_raw(&[1.0, 0.1, 0.0]).unwrap();
        let enrolled = [
            Embedding::from_raw(&[0.0, 1.0, 0.0]).unwrap(),
            Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap(),
            Embedding::from_raw(&[-1.0, 0.0, 0.0]).unwrap(),
        ];

        let best = live.best_match_score(&enrolled).unwrap().unwrap();
        assert!(best > 0.99);
        assert!(live.matches_any(&enrolled, 0.60).unwrap());
        assert!(!live.matches_any(&[], 0.60).unwrap());
    }
}
