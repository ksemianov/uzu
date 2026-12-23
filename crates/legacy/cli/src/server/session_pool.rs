use std::{
    collections::{HashSet, VecDeque},
    sync::{Arc, Mutex},
};

use indexmap::IndexMap;
use tokio::sync::Notify;

type Key = Option<String>;

#[derive(Clone, Copy, Debug)]
pub(crate) struct SessionLimits {
    pub max_cached: usize,
    pub max_active: usize,
}

pub(super) struct SessionPool<T> {
    state: Mutex<PoolState<T>>,
}

struct PoolState<T> {
    limits: SessionLimits,
    first: Option<T>,
    idle: IndexMap<Key, T>,
    active: HashSet<Key>,
    waiting: VecDeque<Arc<Waiter>>,
}

struct Waiter {
    key: Key,
    ready: Notify,
}

/// Dropping a queued request cancels it. Dropping an active one frees its key
/// and capacity. Only put a session back after the turn has finished cleanup.
pub(super) struct SessionSlot<'a, T> {
    pool: &'a SessionPool<T>,
    request: Arc<Waiter>,
    pub session: Option<T>,
}

impl<T> PoolState<T> {
    // Queue in arrival order, skipping keys already in use. A second request
    // for the same key must not consume capacity needed by other chats.
    fn next_ready(&self) -> Option<usize> {
        if self.active.len() == self.limits.max_active {
            return None;
        }
        self.waiting.iter().position(|request| !self.active.contains(&request.key))
    }

    fn wake_next(&self) {
        if let Some(index) = self.next_ready() {
            self.waiting[index].ready.notify_one();
        }
    }
}

impl<T> SessionPool<T> {
    pub fn new(
        first: T,
        limits: SessionLimits,
    ) -> Self {
        Self {
            state: Mutex::new(PoolState {
                limits,
                first: Some(first),
                idle: IndexMap::new(),
                active: HashSet::new(),
                waiting: VecDeque::new(),
            }),
        }
    }

    pub async fn acquire(
        &self,
        key: Key,
    ) -> SessionSlot<'_, T> {
        let mut slot = SessionSlot {
            pool: self,
            request: Arc::new(Waiter {
                key: key.filter(|key| !key.is_empty()),
                ready: Notify::new(),
            }),
            session: None,
        };
        self.state.lock().unwrap().waiting.push_back(Arc::clone(&slot.request));
        let evicted = loop {
            {
                let mut state = self.state.lock().unwrap();
                if let Some(index) = state.next_ready()
                    && Arc::ptr_eq(&state.waiting[index], &slot.request)
                {
                    state.waiting.remove(index);
                    let key = &slot.request.key;
                    state.active.insert(key.clone());
                    slot.session = state.idle.shift_remove(key).or_else(|| state.first.take());
                    state.wake_next();
                    // Active requests also occupy cache slots. Only idle sessions
                    // can be evicted, in order of last use.
                    break if state.active.len() + state.idle.len() > state.limits.max_cached {
                        state.idle.shift_remove_index(0)
                    } else {
                        None
                    };
                }
            }
            // notify_one retains the signal even if the slot became available
            // between checking the queue and starting this wait.
            slot.request.ready.notified().await;
        };
        // Tearing down a session can block. Do it outside the lock and
        // before creating its replacement.
        drop(evicted);
        slot
    }
}

impl<T> Drop for SessionSlot<'_, T> {
    fn drop(&mut self) {
        let mut state = self.pool.state.lock().unwrap();
        if let Some(index) = state.waiting.iter().position(|other| Arc::ptr_eq(other, &self.request)) {
            state.waiting.remove(index);
        } else {
            state.active.remove(&self.request.key);
            if let Some(session) = self.session.take() {
                state.idle.insert(self.request.key.clone(), session);
            }
        }
        state.wake_next();
    }
}

#[cfg(test)]
#[path = "../../unit/server/session_pool_test.rs"]
mod tests;
