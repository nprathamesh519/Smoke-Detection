package com.smokesystem.mobile.utils

import java.util.ArrayDeque

/**
 * Bounded frame queue that drops the oldest queued frame when saturated, keeping RAM bounded
 * and avoiding stale backlog transmission after Wi-Fi stalls.
 */
class BoundedFrameQueue<T>(val maxSize: Int = 2) {
    init {
        require(maxSize >= 1) { "maxSize must be >= 1" }
    }

    private val lock = Any()
    private val deque = ArrayDeque<T>(maxSize)
    private var dropped = 0L

    fun pushDropOldest(item: T): Boolean {
        synchronized(lock) {
            var droppedOld = false
            if (deque.size >= maxSize) {
                deque.removeFirst()
                dropped += 1
                droppedOld = true
            }
            deque.addLast(item)
            return !droppedOld
        }
    }

    fun popLatestAndDropStale(): T? {
        synchronized(lock) {
            if (deque.isEmpty()) return null
            val latest = deque.removeLast()
            val staleCount = deque.size
            if (staleCount > 0) {
                dropped += staleCount
                deque.clear()
            }
            return latest
        }
    }

    fun clear() {
        synchronized(lock) {
            deque.clear()
        }
    }

    fun size(): Int = synchronized(lock) { deque.size }

    fun droppedCount(): Long = synchronized(lock) { dropped }

    fun resetDroppedCount() {
        synchronized(lock) { dropped = 0L }
    }
}
