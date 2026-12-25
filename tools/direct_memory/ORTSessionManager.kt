// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package com.paddle.ocr.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import com.paddle.ocr.EngineConfig
import com.paddle.ocr.model.OCRError
import java.nio.FloatBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import com.paddle.ocr.util.ModelEntropyDirect

class ORTSessionManager(
    private val context: Context,
    private val config: EngineConfig,
) {
    private var env: OrtEnvironment? = null
    private var detSession: OrtSession? = null
    private var recSession: OrtSession? = null
    // Native ORT sessions retain pointers into these direct, read-only buffers.
    // Keep strong references until the matching native session closes successfully.
    private var detModelBuffer: ByteBuffer? = null
    private var recModelBuffer: ByteBuffer? = null
    private var detInputName: String = "x"
    private var recInputName: String = "x"
    var coldLoadTimeMs: Long = 0
        private set

    fun loadModels(detAssetPath: String, recAssetPath: String) {
        check(detSession == null && recSession == null) { "Close existing OCR sessions before loading" }
        val loadStart = System.currentTimeMillis()
        env = OrtEnvironment.getEnvironment()
        val exactOrt = detAssetPath.endsWith(".bpe") && recAssetPath.endsWith(".bpe")
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(config.numThreads)
            if (exactOrt) {
                addConfigEntry("session.use_ort_model_bytes_directly", "1")
                addConfigEntry("session.use_ort_model_bytes_for_initializers", "1")
            }
        }
        try {
            val ortEnv = env ?: throw OCRError.ModelLoadFailed("OCR", Exception("Environment not initialized"))
            try {
                val model = readModelAsset(detAssetPath)
                detModelBuffer = model
                detSession = ortEnv.createSession(model, opts)
                detInputName = detSession!!.inputNames.iterator().next()
            } catch (t: Throwable) {
                throw OCRError.ModelLoadFailed("detection", t)
            }
            try {
                val model = readModelAsset(recAssetPath)
                recModelBuffer = model
                recSession = ortEnv.createSession(model, opts)
                recInputName = recSession!!.inputNames.iterator().next()
            } catch (t: Throwable) {
                throw OCRError.ModelLoadFailed("recognition", t)
            }
            coldLoadTimeMs = System.currentTimeMillis() - loadStart
        } catch (t: Throwable) {
            // On partial initialization, close all created sessions. Retain the
            // backing buffer if native close throws, rather than risking use-after-free.
            try { release() } catch (closeError: Throwable) { t.addSuppressed(closeError) }
            throw t
        } finally {
            opts.close()
        }
    }

    fun runDetection(input: FloatArray, shape: LongArray): Pair<FloatArray, LongArray> {
        val session = detSession
            ?: throw OCRError.ModelLoadFailed("detection", Exception("Session not initialized"))
        val ortEnv = env
            ?: throw OCRError.ModelLoadFailed("detection", Exception("Environment not initialized"))
        return runSession(ortEnv, session, detInputName, input, shape, "detection")
    }

    fun runRecognition(input: FloatArray, shape: LongArray): Pair<FloatArray, LongArray> {
        val session = recSession
            ?: throw OCRError.ModelLoadFailed("recognition", Exception("Session not initialized"))
        val ortEnv = env
            ?: throw OCRError.ModelLoadFailed("recognition", Exception("Environment not initialized"))
        return runSession(ortEnv, session, recInputName, input, shape, "recognition")
    }

    fun release() {
        try {
            try { detSession?.close() } catch (t: Throwable) {
                retainOnCloseFailure(detModelBuffer);throw t
            }
            detSession = null
            detModelBuffer = null
        } finally {
            try {
                try { recSession?.close() } catch (t: Throwable) {
                    retainOnCloseFailure(recModelBuffer);throw t
                }
                recSession = null
                recModelBuffer = null
            } finally {
                if (detSession == null && recSession == null) env = null
            }
        }
    }

    private fun readModelAsset(assetPath: String): ByteBuffer {
        return try {
            context.assets.open(assetPath).use { stream ->
                if (assetPath.endsWith(".bpe")) ModelEntropyDirect.decode(stream)
                else {
                    val bytes = stream.readBytes()
                    val direct = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
                    direct.put(bytes)
                    direct.flip()
                    direct.asReadOnlyBuffer()
                }
            }
        } catch (t: Throwable) {
            throw OCRError.ModelNotFound(assetPath, t)
        }
    }

    private fun runSession(
        ortEnv: OrtEnvironment,
        session: OrtSession,
        inputName: String,
        input: FloatArray,
        shape: LongArray,
        modelName: String,
    ): Pair<FloatArray, LongArray> {
        val tensor = try {
            OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(input), shape)
        } catch (t: Throwable) {
            throw OCRError.InferenceFailed(modelName, t)
        }
        val result = try {
            try {
                session.run(mapOf(inputName to tensor))
            } catch (t: Throwable) {
                throw OCRError.InferenceFailed(modelName, t)
            }
        } finally {
            tensor.close()
        }

        return try {
            try {
                val outputName = session.outputNames.iterator().next()
                val ortValue = result.get(outputName)
                    .orElseThrow { Exception("No output tensor found") }
                val outputTensor = ortValue as? OnnxTensor
                    ?: throw Exception("Output is not an ONNX tensor")
                Pair(copyFloatBuffer(outputTensor.floatBuffer), outputTensor.info.shape)
            } catch (t: Throwable) {
                throw OCRError.InferenceFailed(modelName, t)
            }
        } finally {
            result.close()
        }
    }

    private fun copyFloatBuffer(buffer: FloatBuffer): FloatArray {
        val duplicate = buffer.duplicate()
        duplicate.rewind()
        // ORT v1.21.1 getFloatBuffer() returns an owned heap copy for FLOAT.
        // Reuse that complete array rather than copying the entire logits tensor again.
        if (duplicate.hasArray() && duplicate.arrayOffset() == 0 &&
            duplicate.remaining() == duplicate.array().size) return duplicate.array()
        val output = FloatArray(duplicate.remaining())
        duplicate.get(output)
        return output
    }
    private companion object {
        // A failed native close does not establish that ORT released the buffer.
        // Preserve it for the life of the process rather than free memory still in use.
        private val failedClosures = java.util.Collections.newSetFromMap(
            java.util.IdentityHashMap<ByteBuffer, Boolean>()
        )
        private fun retainOnCloseFailure(buffer: ByteBuffer?) {
            if (buffer != null) synchronized(failedClosures) { failedClosures.add(buffer) }
        }
    }
}
