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

import java.util.Collections;

import org.junit.Before;
import org.junit.Test;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;
import org.opensearch.action.index.IndexResponse;
import org.opensearch.action.support.ActionFilters;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.util.concurrent.ThreadContext;
import org.opensearch.core.action.ActionListener;
import org.opensearch.core.index.shard.ShardId;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.ml.common.finetune.MLFineTuneTaskType;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateRequest;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskCreateResponse;
import org.opensearch.ml.engine.indices.MLIndicesHandler;
import org.opensearch.remote.metadata.client.SdkClient;
import org.opensearch.remote.metadata.client.impl.SdkClientFactory;
import org.opensearch.tasks.Task;
import org.opensearch.test.OpenSearchTestCase;
import org.opensearch.threadpool.ThreadPool;
import org.opensearch.transport.TransportService;
import org.opensearch.transport.client.Client;

public class CreateFineTuneTaskTransportActionTests extends OpenSearchTestCase {

    @Mock
    private Client client;
    SdkClient sdkClient;
    @Mock
    ThreadPool threadPool;
    @Mock
    private TransportService transportService;
    @Mock
    private ActionFilters actionFilters;
    @Mock
    private MLIndicesHandler mlIndicesHandler;
    @Mock
    private MLFeatureEnabledSetting mlFeatureEnabledSetting;

    private CreateFineTuneTaskTransportAction createFineTuneTaskTransportAction;
    ThreadContext threadContext;

    @Before
    public void setup() {
        MockitoAnnotations.openMocks(this);
        sdkClient = SdkClientFactory.createSdkClient(client, NamedXContentRegistry.EMPTY, Collections.emptyMap());
        createFineTuneTaskTransportAction = new CreateFineTuneTaskTransportAction(
            transportService,
            actionFilters,
            client,
            sdkClient,
            mlIndicesHandler,
            mlFeatureEnabledSetting
        );
        Settings settings = Settings.builder().build();
        threadContext = new ThreadContext(settings);
        when(client.threadPool()).thenReturn(threadPool);
        when(threadPool.getThreadContext()).thenReturn(threadContext);
    }

    @Test
    public void testDoExecute_Success() {
        MLFineTuneTaskCreateRequest createRequest = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        ActionListener<MLFineTuneTaskCreateResponse> actionListener = mock(ActionListener.class);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<Boolean> listener = invocation.getArgument(0);
            listener.onResponse(true);
            return null;
        }).when(mlIndicesHandler).initMLFineTuneTaskIndex(any());

        IndexResponse indexResponse = new IndexResponse(
            new ShardId(".plugins-ml-fine-tune-task", "uuid", 0),
            "generated_id",
            1,
            1,
            1,
            true
        );
        doAnswer(invocation -> {
            ActionListener<IndexResponse> listener = invocation.getArgument(1);
            listener.onResponse(indexResponse);
            return null;
        }).when(client).index(any(), any());

        createFineTuneTaskTransportAction.doExecute(task, createRequest, actionListener);
        verify(actionListener).onResponse(any(MLFineTuneTaskCreateResponse.class));
    }

    @Test
    public void testDoExecute_InitIndexFailure() {
        MLFineTuneTaskCreateRequest createRequest = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        ActionListener<MLFineTuneTaskCreateResponse> actionListener = mock(ActionListener.class);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<Boolean> listener = invocation.getArgument(0);
            listener.onFailure(new RuntimeException("init index failure"));
            return null;
        }).when(mlIndicesHandler).initMLFineTuneTaskIndex(any());

        createFineTuneTaskTransportAction.doExecute(task, createRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
        assertEquals("init index failure", argumentCaptor.getValue().getMessage());
    }

    @Test
    public void testDoExecute_InitIndexReturnsFalse() {
        MLFineTuneTaskCreateRequest createRequest = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        ActionListener<MLFineTuneTaskCreateResponse> actionListener = mock(ActionListener.class);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<Boolean> listener = invocation.getArgument(0);
            listener.onResponse(false);
            return null;
        }).when(mlIndicesHandler).initMLFineTuneTaskIndex(any());

        createFineTuneTaskTransportAction.doExecute(task, createRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
        assertEquals("No response to create ML fine tune task index", argumentCaptor.getValue().getMessage());
    }

    @Test
    public void testDoExecute_IndexFailure() {
        MLFineTuneTaskCreateRequest createRequest = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        ActionListener<MLFineTuneTaskCreateResponse> actionListener = mock(ActionListener.class);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<Boolean> listener = invocation.getArgument(0);
            listener.onResponse(true);
            return null;
        }).when(mlIndicesHandler).initMLFineTuneTaskIndex(any());

        doAnswer(invocation -> {
            ActionListener<IndexResponse> listener = invocation.getArgument(1);
            listener.onFailure(new RuntimeException("index failure"));
            return null;
        }).when(client).index(any(), any());

        createFineTuneTaskTransportAction.doExecute(task, createRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
    }

    @Test
    public void testDoExecute_ContextException() {
        MLFineTuneTaskCreateRequest createRequest = MLFineTuneTaskCreateRequest
            .builder()
            .taskType(MLFineTuneTaskType.FINE_TUNE)
            .indexName("test_index")
            .indexId("test_index_id")
            .fieldName("test_field")
            .build();
        ActionListener<MLFineTuneTaskCreateResponse> actionListener = mock(ActionListener.class);
        Task task = mock(Task.class);

        doAnswer(invocation -> {
            ActionListener<Boolean> listener = invocation.getArgument(0);
            listener.onResponse(true);
            return null;
        }).when(mlIndicesHandler).initMLFineTuneTaskIndex(any());

        when(threadPool.getThreadContext()).thenThrow(new RuntimeException("context error"));

        createFineTuneTaskTransportAction.doExecute(task, createRequest, actionListener);
        ArgumentCaptor<Exception> argumentCaptor = ArgumentCaptor.forClass(Exception.class);
        verify(actionListener).onFailure(argumentCaptor.capture());
    }
}
