package com.smokesystem.mobile

import com.smokesystem.mobile.utils.BoundedFrameQueue
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class BoundedFrameQueueTest {
    @Test
    fun boundsQueueSizeAndDropsOldestFrames() {
        val queue = BoundedFrameQueue<ByteArray>(maxSize = 2)
        assertTrue(queue.pushDropOldest(byteArrayOf(1)))
        assertTrue(queue.pushDropOldest(byteArrayOf(2)))
        assertFalse(queue.pushDropOldest(byteArrayOf(3))) // drops frame 1
        assertFalse(queue.pushDropOldest(byteArrayOf(4))) // drops frame 2

        assertEquals(2, queue.size())
        assertEquals(2L, queue.droppedCount())

        val latest = queue.popLatestAndDropStale()!!
        assertEquals(4.toByte(), latest[0])
        assertEquals(0, queue.size())
        assertEquals(3L, queue.droppedCount()) // frame 3 dropped when popping latest 4
        assertNull(queue.popLatestAndDropStale())
    }

    @Test
    fun clearReleasesPendingReferences() {
        val queue = BoundedFrameQueue<ByteArray>(maxSize = 2)
        queue.pushDropOldest(byteArrayOf(9))
        queue.pushDropOldest(byteArrayOf(10))
        queue.clear()
        assertEquals(0, queue.size())
    }
}
