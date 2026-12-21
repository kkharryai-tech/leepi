import { useEffect, useState } from 'react'
import { useRAGConfigQuery } from '@/hooks/queries/use-intelligence'
import { useUpdateRAGConfig } from '@/hooks/mutations/use-intelligence-mutations'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Label } from '@/components/ui/label'
import { Input } from '@/components/ui/input'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Slider } from '@/components/ui/slider'
import { toast } from 'sonner'

export function ModelConfig() {
    const { data: ragConfig, isLoading } = useRAGConfigQuery()
    const updateMutation = useUpdateRAGConfig()
    const [formData, setFormData] = useState<any>(null)

    useEffect(() => {
        if (ragConfig) {
            setFormData(ragConfig)
        }
    }, [ragConfig])

    const handleChange = (field: string, value: any) => {
        setFormData((prev: any) => ({ ...prev, [field]: value }))
    }

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault()
        try {
            await updateMutation.mutateAsync(formData)
            toast.success('Configuration updated successfully')
        } catch (error) {
            toast.error('Failed to update configuration')
        }
    }

    if (isLoading || !formData) {
        return (
            <div className="space-y-4" data-testid="loading-skeleton">
                <div className="h-48 bg-muted rounded animate-pulse" />
                <div className="h-48 bg-muted rounded animate-pulse" />
            </div>
        )
    }

    return (
        <form onSubmit={handleSubmit} className="space-y-6">
            <Card>
                <CardHeader>
                    <CardTitle>Generation Settings</CardTitle>
                    <CardDescription>Configure how the LLM generates responses.</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div className="space-y-2">
                        <Label htmlFor="model">Model</Label>
                        <Select
                            value={formData.default_model}
                            onValueChange={(val) => handleChange('default_model', val)}
                        >
                            <SelectTrigger id="model">
                                <SelectValue placeholder="Select model" />
                            </SelectTrigger>
                            <SelectContent>
                                <SelectItem value="gpt-4">GPT-4</SelectItem>
                                <SelectItem value="gpt-3.5-turbo">GPT-3.5 Turbo</SelectItem>
                                <SelectItem value="claude-3-opus">Claude 3 Opus</SelectItem>
                                <SelectItem value="claude-3-sonnet">Claude 3 Sonnet</SelectItem>
                                <SelectItem value="llama3">Llama 3 (Ollama)</SelectItem>
                                <SelectItem value="mistral">Mistral (Ollama)</SelectItem>
                                <SelectItem value="gemma">Gemma (Ollama)</SelectItem>
                            </SelectContent>
                        </Select>
                    </div>

                    <div className="space-y-2">
                        <div className="flex justify-between">
                            <Label htmlFor="temperature">Temperature</Label>
                            <span className="text-sm text-muted-foreground">{formData.default_temperature}</span>
                        </div>
                        <Slider
                            id="temperature"
                            min={0}
                            max={2}
                            step={0.1}
                            value={[formData.default_temperature]}
                            onValueChange={(vals) => handleChange('default_temperature', vals[0])}
                        />
                    </div>

                    <div className="space-y-2">
                        <Label htmlFor="max_tokens">Max Tokens</Label>
                        <Input
                            id="max_tokens"
                            type="number"
                            value={formData.default_max_tokens}
                            onChange={(e) => handleChange('default_max_tokens', parseInt(e.target.value))}
                        />
                    </div>
                </CardContent>
            </Card>

            <Card>
                <CardHeader>
                    <CardTitle>Retrieval Settings</CardTitle>
                    <CardDescription>Configure how context is retrieved from documents.</CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                    <div className="space-y-2">
                        <Label htmlFor="top_k">Top K (Chunks to retrieve)</Label>
                        <Input
                            id="top_k"
                            type="number"
                            value={formData.default_top_k}
                            onChange={(e) => handleChange('default_top_k', parseInt(e.target.value))}
                        />
                    </div>

                    <div className="flex items-center justify-between">
                        <Label htmlFor="rerank">Enable Reranking</Label>
                        <Switch
                            id="rerank"
                            checked={formData.rerank_enabled}
                            onCheckedChange={(checked) => handleChange('rerank_enabled', checked)}
                        />
                    </div>

                    <div className="space-y-2">
                        <div className="flex justify-between">
                            <Label htmlFor="min_score">Minimum Relevance Score</Label>
                            <span className="text-sm text-muted-foreground">{formData.min_relevance_score}</span>
                        </div>
                        <Slider
                            id="min_score"
                            min={0}
                            max={1}
                            step={0.05}
                            value={[formData.min_relevance_score]}
                            onValueChange={(vals) => handleChange('min_relevance_score', vals[0])}
                        />
                    </div>
                </CardContent>
            </Card>

            <div className="flex justify-end">
                <Button type="submit">Save Changes</Button>
            </div>
        </form>
    )
}
