package com.demo.litertlm

import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.LogSeverity
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class MainActivity : AppCompatActivity() {

    private enum class RunBackend(val label: String) {
        GPU("GPU"),
        NPU("NPU"),
        CPU("CPU")
    }

    private lateinit var tvModelInfo: TextView
    private lateinit var tvStatus: TextView
    private lateinit var tvMetrics: TextView
    private lateinit var tvChat: TextView
    private lateinit var scrollView: ScrollView
    private lateinit var etInput: EditText
    private lateinit var btnSend: Button
    private lateinit var btnSwitchBackend: Button
    private lateinit var btnClear: TextView

    private var engine: Engine? = null
    private var conversation: Conversation? = null
    private var currentBackend = RunBackend.GPU
    private var isGenerating = false
    private var activeJob: Job? = null
    private val chatLog = StringBuilder()

    companion object {
        private const val GPU_CPU_MODEL = "Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm"
        private const val NPU_MODEL = "sm8850_npu_model.litertlm"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvModelInfo = findViewById(R.id.tvModelInfo)
        tvStatus = findViewById(R.id.tvStatus)
        tvMetrics = findViewById(R.id.tvMetrics)
        tvChat = findViewById(R.id.tvChat)
        scrollView = findViewById(R.id.scrollView)
        etInput = findViewById(R.id.etInput)
        btnSend = findViewById(R.id.btnSend)
        btnSwitchBackend = findViewById(R.id.btnSwitchBackend)
        btnClear = findViewById(R.id.btnClear)

        // 如果已推送 SM8850 NPU 模型，则默认直接走 NPU 加速；否则默认走 GPU
        if (File(filesDir, NPU_MODEL).exists()) {
            currentBackend = RunBackend.NPU
        }
        btnSwitchBackend.text = "后端: ${currentBackend.label}"

        findViewById<Button>(R.id.btnPrompt1).setOnClickListener {
            sendPrompt("请用 3 句话通俗介绍一下什么是 Google LiteRT。")
        }
        findViewById<Button>(R.id.btnPrompt2).setOnClickListener {
            sendPrompt("请写一首关于春天的五言绝句。")
        }
        findViewById<Button>(R.id.btnPrompt3).setOnClickListener {
            sendPrompt("大模型部署在手机端侧离线运行，有哪些核心优势？简明列出 3 点。")
        }

        btnSend.setOnClickListener {
            val text = etInput.text.toString().trim()
            if (text.isNotEmpty()) {
                etInput.setText("")
                sendPrompt(text)
            }
        }

        btnSwitchBackend.setOnClickListener {
            if (isGenerating) return@setOnClickListener
            currentBackend = when (currentBackend) {
                RunBackend.GPU -> RunBackend.NPU
                RunBackend.NPU -> RunBackend.CPU
                RunBackend.CPU -> RunBackend.GPU
            }
            btnSwitchBackend.text = "后端: ${currentBackend.label}"
            initModel()
        }

        btnClear.setOnClickListener {
            if (isGenerating) return@setOnClickListener
            chatLog.clear()
            tvChat.text = ""
            tvMetrics.text = "首字延迟: --  |  速度: --  |  总耗时: --"
            resetConversation()
        }

        initModel()
    }

    private fun resolveModelFile(backend: RunBackend): File {
        val targetName = if (backend == RunBackend.NPU) NPU_MODEL else GPU_CPU_MODEL
        val internalFile = File(filesDir, targetName)
        if (internalFile.exists() && internalFile.length() > 0) return internalFile
        val extFile = File(File(getExternalFilesDir(null), "models"), targetName)
        if (extFile.exists() && extFile.length() > 0) return extFile
        return internalFile
    }

    private fun initModel() {
        btnSend.isEnabled = false
        btnSwitchBackend.isEnabled = false
        val targetBackend = currentBackend
        tvModelInfo.text = if (targetBackend == RunBackend.NPU) {
            "SM8850 Hexagon NPU 专属模型 · 离线运行"
        } else {
            "Qwen3-0.6B (INT4 · 关闭思考链) · 离线运行"
        }
        tvStatus.text = "状态：正在使用 ${targetBackend.label} 后端加载模型..."

        lifecycleScope.launch {
            val startMs = SystemClock.elapsedRealtime()
            val result = withContext(Dispatchers.IO) {
                runCatching {
                    conversation?.close()
                    conversation = null
                    engine?.close()
                    engine = null

                    val modelFile = resolveModelFile(targetBackend)
                    if (!modelFile.exists()) {
                        if (targetBackend == RunBackend.NPU) {
                            error("尚未推入 SM8850 专属 NPU 模型（$NPU_MODEL）。\n请先推送 NPU 预编译 .litertlm，或点击右上角切回 GPU 体验。")
                        } else {
                            error("未找到模型文件：${modelFile.absolutePath}")
                        }
                    }

                    Engine.setNativeMinLogSeverity(LogSeverity.INFO)
                    val litertBackend = when (targetBackend) {
                        RunBackend.NPU -> Backend.NPU(nativeLibraryDir = applicationInfo.nativeLibraryDir)
                        RunBackend.GPU -> Backend.GPU()
                        RunBackend.CPU -> Backend.CPU()
                    }
                    val config = EngineConfig(
                        modelPath = modelFile.absolutePath,
                        backend = litertBackend,
                        cacheDir = cacheDir.absolutePath,
                        maxNumTokens = if (targetBackend == RunBackend.NPU) null else 4096
                    )
                    val newEngine = Engine(config)
                    newEngine.initialize()
                    val conv = newEngine.createConversation(
                        ConversationConfig(
                            systemInstruction = Contents.of("你是一个运行在手机端侧的中文 AI 助手，直接简洁作答，不要输出思考过程。")
                        )
                    )
                    engine = newEngine
                    conversation = conv
                    modelFile.length() / (1024 * 1024)
                }
            }

            val costMs = SystemClock.elapsedRealtime() - startMs
            result.onSuccess { sizeMb ->
                tvStatus.text = "状态：就绪（${targetBackend.label} · ${sizeMb}MB · 加载 ${costMs}ms）"
                btnSend.isEnabled = true
                btnSwitchBackend.isEnabled = true
                if (chatLog.isEmpty()) {
                    chatLog.append("【系统】已通过 ${targetBackend.label} 后端加载完成，支持飞行模式纯离线推理。\n\n")
                    tvChat.text = chatLog.toString()
                }
            }.onFailure { err ->
                tvStatus.text = "状态：加载失败（${targetBackend.label}）"
                btnSwitchBackend.isEnabled = true
                chatLog.append("【${targetBackend.label} 加载提示】${err.message}\n\n")
                tvChat.text = chatLog.toString()
                scrollToBottom()
            }
        }
    }

    private fun resetConversation() {
        val eng = engine ?: return
        lifecycleScope.launch(Dispatchers.IO) {
            runCatching {
                conversation?.close()
                conversation = eng.createConversation(
                    ConversationConfig(
                        systemInstruction = Contents.of("你是一个运行在手机端侧的中文 AI 助手，直接简洁作答，不要输出思考过程。")
                    )
                )
            }
        }
    }

    private fun sendPrompt(prompt: String) {
        val conv = conversation
        if (conv == null || isGenerating) return

        isGenerating = true
        btnSend.isEnabled = false
        btnSwitchBackend.isEnabled = false
        val backendName = currentBackend.label
        tvStatus.text = "状态：端侧 $backendName 正在推理..."

        chatLog.append("你：$prompt\n")
        chatLog.append("AI：")
        tvChat.text = chatLog.toString()
        scrollToBottom()

        // 对 Qwen3 默认附加 /no_think 关闭冗余思考链，大幅缩短等待时间
        val effectivePrompt = if (currentBackend != RunBackend.NPU && !prompt.contains("/think")) {
            "$prompt /no_think"
        } else {
            prompt
        }

        val startMs = SystemClock.elapsedRealtime()
        var firstTokenMs = -1L
        var charCount = 0
        var lastUiUpdateMs = 0L

        activeJob = lifecycleScope.launch {
            runCatching {
                withContext(Dispatchers.IO) {
                    suspend fun runOnce(targetConv: Conversation) {
                        targetConv.sendMessageAsync(effectivePrompt).collect { chunk ->
                            val text = chunk.toString()
                            val now = SystemClock.elapsedRealtime()
                            if (firstTokenMs < 0 && text.isNotBlank()) {
                                firstTokenMs = now - startMs
                            }
                            charCount += text.length
                            chatLog.append(text)
                            if (now - lastUiUpdateMs >= 60L) {
                                lastUiUpdateMs = now
                                val snapshot = chatLog.toString()
                                withContext(Dispatchers.Main) {
                                    tvChat.text = snapshot
                                    scrollToBottom()
                                }
                            }
                        }
                    }

                    runOnce(conv)
                    // 若上下文满或提前输出 EOS 导致空响应，自动重建会话并重试一次
                    if (charCount == 0) {
                        val eng = engine
                        if (eng != null) {
                            runCatching { conversation?.close() }
                            val fresh = eng.createConversation(
                                ConversationConfig(
                                    systemInstruction = Contents.of("你是一个运行在手机端侧的中文 AI 助手，直接简洁作答，不要输出思考过程。")
                                )
                            )
                            conversation = fresh
                            runOnce(fresh)
                        }
                    }
                }
            }.onFailure { err ->
                chatLog.append("\n[推理异常: ${err.message}]")
            }

            val totalMs = (SystemClock.elapsedRealtime() - startMs).coerceAtLeast(1L)
            val ttftText = if (firstTokenMs >= 0) "${firstTokenMs}ms" else "--"
            val speed = charCount * 1000.0 / totalMs
            tvMetrics.text = String.format(
                "首字延迟: %s  |  速度: %.1f 字/秒  |  总耗时: %.2fs",
                ttftText, speed, totalMs / 1000.0
            )
            chatLog.append("\n\n")
            tvChat.text = chatLog.toString()
            scrollToBottom()

            tvStatus.text = "状态：就绪（$backendName 推理完成）"
            isGenerating = false
            btnSend.isEnabled = true
            btnSwitchBackend.isEnabled = true
        }
    }

    private fun scrollToBottom() {
        scrollView.post { scrollView.fullScroll(View.FOCUS_DOWN) }
    }

    override fun onDestroy() {
        super.onDestroy()
        activeJob?.cancel()
        runCatching { conversation?.close() }
        runCatching { engine?.close() }
    }
}
