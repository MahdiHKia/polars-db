use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;

use polars::frame::DataFrame;

use crate::error::DbError;

/// Shared in-memory frame store.
#[derive(Clone)]
pub struct Store {
    inner: Arc<RwLock<HashMap<String, DataFrame>>>,
}

impl Store {
    pub fn new() -> Self {
        Store {
            inner: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Insert or replace a named DataFrame.
    pub async fn set(&self, name: String, df: DataFrame) {
        self.inner.write().await.insert(name, df);
    }

    /// Retrieve a clone of the named DataFrame.
    pub async fn get(&self, name: &str) -> Result<DataFrame, DbError> {
        self.inner
            .read()
            .await
            .get(name)
            .cloned()
            .ok_or_else(|| DbError::FrameNotFound(name.to_string()))
    }

    /// Remove a named DataFrame.
    pub async fn drop_frame(&self, name: &str) -> Result<(), DbError> {
        let removed = self.inner.write().await.remove(name);
        if removed.is_some() {
            Ok(())
        } else {
            Err(DbError::FrameNotFound(name.to_string()))
        }
    }

    /// Return sorted list of frame names.
    pub async fn list(&self) -> Vec<String> {
        let mut names: Vec<String> = self.inner.read().await.keys().cloned().collect();
        names.sort();
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::*;

    fn make_df() -> DataFrame {
        df! {
            "a" => [1i32, 2, 3],
            "b" => ["x", "y", "z"],
        }
        .unwrap()
    }

    #[tokio::test]
    async fn test_set_get() {
        let store = Store::new();
        let df = make_df();
        store.set("frame1".into(), df.clone()).await;
        let result = store.get("frame1").await.unwrap();
        assert_eq!(result.shape(), df.shape());
    }

    #[tokio::test]
    async fn test_get_missing() {
        let store = Store::new();
        let err = store.get("missing").await.unwrap_err();
        assert!(matches!(err, DbError::FrameNotFound(_)));
    }

    #[tokio::test]
    async fn test_list() {
        let store = Store::new();
        store.set("b_frame".into(), make_df()).await;
        store.set("a_frame".into(), make_df()).await;
        let names = store.list().await;
        assert_eq!(names, vec!["a_frame", "b_frame"]);
    }

    #[tokio::test]
    async fn test_drop() {
        let store = Store::new();
        store.set("frame1".into(), make_df()).await;
        store.drop_frame("frame1").await.unwrap();
        assert!(store.list().await.is_empty());
    }

    #[tokio::test]
    async fn test_drop_missing() {
        let store = Store::new();
        let err = store.drop_frame("nope").await.unwrap_err();
        assert!(matches!(err, DbError::FrameNotFound(_)));
    }
}
