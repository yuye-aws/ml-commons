/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.action.finetune;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;
import static org.opensearch.index.seqno.SequenceNumbers.UNASSIGNED_PRIMARY_TERM;
import static org.opensearch.index.seqno.SequenceNumbers.UNASSIGNED_SEQ_NO;

import java.io.IOException;
import java.time.Instant;
import java.util.Collections;

import org.junit.Before;
import org.junit.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;
import org.opensearch.action.get.GetResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.util.concurrent.ThreadContext;
import org.opensearch.common.xcontent.XContentFactory;
import org.opensearch.core.action.ActionListener;
import org.opensearch.core.common.bytes.BytesReference;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.core.xcontent.ToXContent;
import org.opensearch.core.xcontent.XContentBuilder;
import org.opensearch.index.IndexNotFoundException;
import org.opensearch.index.get.GetResult;
import org.opensearch.ml.common.MLTaskState;
import org.opensearch.ml.common.finetune.MLFineTuneTask;
import org.opensearch.ml.common.finetune.MLFineTuneTaskType;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskGetRequest;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskGetResponse;
import org.opensearch.remote.metadata.client.SdkClient;
import org.opensearch.remote.metadata.client.impl.SdkClientFactory;
import org.opensearch.tasks.Task;
import org.opensearch.test.OpenSearchTestCase;
import org.opensearch.threadpool.ThreadPool;
import org.opensearch.transport.TransportService;
import org.opensearch.transport.client.Client;

public class GetFineTuneTaskTransportActionTests extends OpenSearchTestCase {

    @Mock
    private Client client;
    SdkClient sdkClient;
    @Mock
    ThreadPool threadPool;
    @Mock
    private NamedXContentRegistry xContentRegistry;
    @Mock
    private TransportService transportService;
    @Mock
    private ActionFilters actionFilters;
    @Mock
    private MLFeatureEnabledSetting mlFeatureEnabledSetting;

    private GetFineTuneTaskTransportAction getFineTuneTaskTransportAction;
    ThreadContext threadContext;

    @Before
    public void setup() {
        MockitoAnnotations.openMocks(this);
        sdkClient = SdkClientFactory.createSdkClient(client, NamedXContentRegistry.EMPTY, Collections.emptyMap());
        getFineTuneTaskTransportAction = new GetFineTuneTaskTransportAction(
            transportService,
            actionFilters,
            client,
            sdkClient,
            xContentRegistry,
            mlFeatureEnabledSetting
        );
        Settings settings = Settings.builder().build();
        threadContext = new ThreadContext(settings);
        when(client.threadPool()).thenReturn(threadPool);
        when(threadPool.getThreadContext()).thenReturn(threadContext);
    }

    @Test
    public void testDoExecute_Success() throws IOException {
        String taskId = "test_task_id";
        GetResponse getResponse = prepareMLFineTuneTaskGetResponse(taskId);
        ActionListener<MLFineTuneTaskGetResponse> actionListener = mock(ActionListener.class);
        MLFineTuneTaskGetRequest getRequest = new MLFineTuneTaskGetRequest(taskId, null);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<GetResponse> listener = invocation.getArgument(1);
            listener.onResponse(getResponse);
            return null;
        }).when(client).get(any(), any());

        getFineTuneTaskTransportAction.doExecute(task, getRequest, actionListener);
        verify(actionListener).onResponse(any(MLFineTuneTaskGetResponse.class));
    }

    @Test
    public void testDoExecute_Failure_Get() {
        String taskId = "test_task_id";
        ActionListener<MLFineTuneTaskGetResponse> actionListener = mock(ActionListener.class);
        MLFineTuneTaskGetRequest getRequest = new MLFineTuneTaskGetRequest(taskId, null);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<GetResponse> listener = invocation.getArgument(1);
            listener.onFailure(new RuntimeException("get failure"));
            return null;
        }).when(client).get(any(), any());

        getFineTuneTaskTransportAction.doExecute(task, getRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
    }

    @Test
    public void testDoExecute_Failure_IndexNotFound() {
        String taskId = "test_task_id";
        ActionListener<MLFineTuneTaskGetResponse> actionListener = mock(ActionListener.class);
        MLFineTuneTaskGetRequest getRequest = new MLFineTuneTaskGetRequest(taskId, null);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<GetResponse> listener = invocation.getArgument(1);
            listener.onFailure(new IndexNotFoundException("index not found"));
            return null;
        }).when(client).get(any(), any());

        getFineTuneTaskTransportAction.doExecute(task, getRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
        assertEquals("Failed to find fine tune task", argumentCaptor.getValue().getMessage());
    }

    @Test
    public void testDoExecute_NotFound() {
        String taskId = "test_task_id";
        ActionListener<MLFineTuneTaskGetResponse> actionListener = mock(ActionListener.class);
        MLFineTuneTaskGetRequest getRequest = new MLFineTuneTaskGetRequest(taskId, null);
        Task task = mock(Task.class);

        GetResult getResult = new GetResult(
            ".plugins-ml-fine-tune-task",
            "fake_id",
            UNASSIGNED_SEQ_NO,
            UNASSIGNED_PRIMARY_TERM,
            -1L,
            false,
            null,
            null,
            null
        );
        doAnswer(invocation -> {
            ActionListener<GetResponse> listener = invocation.getArgument(1);
            listener.onResponse(new GetResponse(getResult));
            return null;
        }).when(client).get(any(), any());

        getFineTuneTaskTransportAction.doExecute(task, getRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
        assertEquals("Failed to find fine tune task", argumentCaptor.getValue().getMessage());
    }

    @Test
    public void testDoExecute_Context_Exception() {
        String taskId = "test_task_id";
        ActionListener<MLFineTuneTaskGetResponse> actionListener = mock(ActionListener.class);
        MLFineTuneTaskGetRequest getRequest = new MLFineTuneTaskGetRequest(taskId, null);
        Task task = mock(Task.class);

        when(threadPool.getThreadContext()).thenThrow(new RuntimeException("context error"));

        getFineTuneTaskTransportAction.doExecute(task, getRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
    }

    private GetResponse prepareMLFineTuneTaskGetResponse(String taskId) throws IOException {
        MLFineTuneTask mlFineTuneTask = MLFineTuneTask
            .builder()
            .taskId(taskId)
            .modelId("test_model_id")
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .state(MLTaskState.RUNNING)
            .indexName("test_index")
            .fieldName("test_field")
            .createTime(Instant.now())
            .lastUpdateTime(Instant.now())
            .build();

        XContentBuilder content = mlFineTuneTask.toXContent(XContentFactory.jsonBuilder(), ToXContent.EMPTY_PARAMS);
        BytesReference bytesReference = BytesReference.bytes(content);
        GetResult getResult = new GetResult("indexName", taskId, 111L, 111L, 111L, true, bytesReference, null, null);
        return new GetResponse(getResult);
    }
}
