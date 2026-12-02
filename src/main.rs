//! Minimal Vulkan dispatch for shader.comp.spv.
//!
//! Usage: mesa-llvmpipe-physical-load shader.comp.spv [--device N]
//!
//! The shader loads a 64-bit address from a push constant and only performs
//! the PhysicalStorageBuffer load when the address is below 2^48. The runner
//! passes 1 << 48, so the load must never execute. llvmpipe 25.2.8 (LLVM
//! 20.1.2) with GALLIUM_OVERRIDE_CPU_CAPS=avx or sse2 emits the load anyway
//! and faults.

use anyhow::{anyhow, Result};
use ash::vk;
use std::ffi::CStr;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .ok_or_else(|| anyhow!("usage: {} shader.comp.spv [--device N]", args[0]))?;
    let device_index = args
        .windows(2)
        .find(|w| w[0] == "--device")
        .and_then(|w| w[1].parse::<usize>().ok());
    let valid = args.iter().any(|a| a == "--valid");
    let words = read_spirv(path)?;
    unsafe { run(&words, device_index, valid) }
}

fn read_spirv(path: &str) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(anyhow!("{path}: length is not a multiple of 4"));
    }
    let mut words = vec![0u32; bytes.len() / 4];
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        words[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(words)
}

unsafe fn run(words: &[u32], device_index: Option<usize>, valid: bool) -> Result<()> {
    let entry = ash::Entry::load()?;
    let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
    let instance_info = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = entry.create_instance(&instance_info, None)?;

    let pds = instance.enumerate_physical_devices()?;
    let pd = *pds
        .get(device_index.unwrap_or(0))
        .ok_or_else(|| anyhow!("no Vulkan device at that index"))?;
    let props = instance.get_physical_device_properties(pd);
    let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy();
    println!("device: {name}");

    let families = instance.get_physical_device_queue_family_properties(pd);
    let family = families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .ok_or_else(|| anyhow!("no compute queue"))? as u32;

    let mut features = vk::PhysicalDeviceFeatures::default();
    features.shader_int64 = vk::TRUE;
    let mut bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
    bda.buffer_device_address = vk::TRUE;
    let priorities = [1.0f32];
    let queue_info = vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities);
    let device_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(std::slice::from_ref(&queue_info))
        .enabled_features(&features)
        .push_next(&mut bda);
    let device = instance.create_device(pd, &device_info, None)?;
    let queue = device.get_device_queue(family, 0);

    // Output storage buffer, 4 bytes.
    let buffer_info = vk::BufferCreateInfo::default()
        .size(4)
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = device.create_buffer(&buffer_info, None)?;
    let req = device.get_buffer_memory_requirements(buffer);
    let memory_type = find_memory_type(
        &instance,
        pd,
        req.memory_type_bits,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(memory_type);
    let memory = device.allocate_memory(&alloc_info, None)?;
    device.bind_buffer_memory(buffer, memory, 0)?;
    let map = device.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())? as *mut u8;
    std::ptr::write_bytes(map, 0, 4);

    let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    let buffer_address = device.get_buffer_device_address(&address_info);
    if valid {
        anyhow::ensure!(
            buffer_address < (1u64 << 48),
            "control buffer address {buffer_address:#x} is not below 2^48"
        );
    }

    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)];
    let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
    let set_layout = device.create_descriptor_set_layout(&set_layout_info, None)?;

    let pool_size = vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1);
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(std::slice::from_ref(&pool_size));
    let pool = device.create_descriptor_pool(&pool_info, None)?;
    let set_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&set_layout));
    let set = device.allocate_descriptor_sets(&set_info)?[0];
    let buffer_info = vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(4);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(std::slice::from_ref(&buffer_info));
    device.update_descriptor_sets(&[write], &[]);

    let push_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(8);
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&set_layout))
        .push_constant_ranges(std::slice::from_ref(&push_range));
    let pipeline_layout = device.create_pipeline_layout(&layout_info, None)?;

    let module_info = vk::ShaderModuleCreateInfo::default().code(words);
    let module = device.create_shader_module(&module_info, None)?;
    let entry_name = CStr::from_bytes_with_nul(b"main\0")?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(entry_name);
    let pipeline_info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(pipeline_layout);
    let pipeline = device
        .create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
        .map_err(|(_, e)| e)?[0];

    let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
    let cmd_pool = device.create_command_pool(&pool_info, None)?;
    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(cmd_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = device.allocate_command_buffers(&alloc)?[0];
    let begin = vk::CommandBufferBeginInfo::default();
    device.begin_command_buffer(cmd, &begin)?;
    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
    device.cmd_bind_descriptor_sets(
        cmd,
        vk::PipelineBindPoint::COMPUTE,
        pipeline_layout,
        0,
        &[set],
        &[],
    );
    let address: u64 = if valid { buffer_address } else { 1u64 << 48 };
    println!(
        "{} address: {address:#x}",
        if valid { "control" } else { "fault" }
    );
    device.cmd_push_constants(
        cmd,
        pipeline_layout,
        vk::ShaderStageFlags::COMPUTE,
        0,
        &address.to_ne_bytes(),
    );
    device.cmd_dispatch(cmd, 1, 1, 1);
    device.end_command_buffer(cmd)?;

    let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
    device.queue_submit(queue, &[submit], vk::Fence::null())?;
    device.device_wait_idle()?;

    let value = std::ptr::read_unaligned(map as *const u32);
    println!(
        "dispatch returned, output = {value} ({})",
        if valid { "valid address" } else { "fault address" }
    );

    device.destroy_command_pool(cmd_pool, None);
    device.destroy_pipeline(pipeline, None);
    device.destroy_shader_module(module, None);
    device.destroy_pipeline_layout(pipeline_layout, None);
    device.destroy_descriptor_pool(pool, None);
    device.destroy_descriptor_set_layout(set_layout, None);
    device.unmap_memory(memory);
    device.destroy_buffer(buffer, None);
    device.free_memory(memory, None);
    device.destroy_device(None);
    instance.destroy_instance(None);
    Ok(())
}

unsafe fn find_memory_type(
    instance: &ash::Instance,
    pd: vk::PhysicalDevice,
    bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32> {
    let props = instance.get_physical_device_memory_properties(pd);
    for i in 0..props.memory_type_count {
        if bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(required)
        {
            return Ok(i);
        }
    }
    Err(anyhow!("no host-visible memory type"))
}
